import pytest
import torch

from msk_envs.train.inference import policy_from_checkpoint
from msk_envs.train.nets.ppo_networks import PPOActor, PPOCritic
from msk_envs.train.ppo import PPOConfig


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_ppo_precision_and_checkpoint(bf16, device):
    if bf16 and device == "cuda" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 unavailable")
    cfg = PPOConfig(actor_hidden_dims=[32, 32], bf16=bf16)
    actor = PPOActor(12, 8, cfg.actor_hidden_dims, cfg.init_std, bf16=bf16, device=device)
    critic = PPOCritic(12, [32, 32], bf16=bf16, device=device)
    obs = torch.randn(16, 12, device=device)
    hidden = []
    handle = actor.actor[0].register_forward_hook(lambda _, inputs, output: hidden.append(output.dtype))
    actions, old_log_probs, old_mu, old_sigma = actor.act(obs)
    handle.remove()
    assert hidden == [torch.bfloat16 if bf16 and device == "cuda" else torch.float32]
    log_probs, entropy, mu, sigma = actor.evaluate_actions(obs, actions)
    values = critic(obs)
    for tensor in (actions, log_probs, entropy, mu, sigma, values):
        assert tensor.dtype == torch.float32
    torch.testing.assert_close(log_probs, old_log_probs)
    torch.testing.assert_close(mu, old_mu)
    torch.testing.assert_close(sigma, old_sigma)
    (log_probs.mean() + values.mean()).backward()
    for param in [*actor.parameters(), *critic.parameters()]:
        assert param.grad.dtype == torch.float32 and param.grad.isfinite().all()

    args = vars(cfg).copy()
    if not bf16:
        del args["bf16"]  # legacy checkpoints
    checkpoint = {"args": args, "actor_state_dict": actor.state_dict(), "obs_normalizer_state": {}}
    policy = policy_from_checkpoint(checkpoint, deterministic=True).to(device)
    assert policy.actor.bf16 == bf16
    torch.testing.assert_close(policy(obs), old_mu)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA graph replay")
@pytest.mark.parametrize("optimizer", ["muon", "adamw"])
def test_ppo_graph_updates_and_resume(optimizer, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from msk_envs.train.ppo import PPOTrainer

    monkeypatch.setattr("msk_envs.train.ppo.trainer.make_logging_helper", lambda *a, **k: None)
    env = SimpleNamespace(num_worlds=16, num_muscles=2, num_obs=lambda: 8, num_actions=lambda: 3)
    device = torch.device("cuda")

    def make(graph):
        torch.manual_seed(123)
        cfg = PPOConfig(num_envs=16, num_steps_per_env=1, num_mini_batches=1, optimizer=optimizer,
                        actor_hidden_dims=[16], critic_hidden_dims=[16], weight_decay=.01,
                        cuda_graph=graph, compile=False)
        return PPOTrainer(cfg, env, None, None, device)

    eager, graph = make(False), make(True)
    for i in range(9):
        obs = torch.randn(16, 8, device=device)
        with torch.no_grad():
            actions, probs, mu, std = eager.actor.act(obs)
            values = eager.critic(obs)
        batch = dict(observations=obs, actions=actions, old_log_probs=probs, old_mu=mu, old_sigma=std,
                     values=values, returns=torch.randn_like(values), advantages=torch.randn_like(values))
        lr = 0.0 if i == 6 else .0004 / (1 + i)
        for trainer in (eager, graph):
            trainer.set_learning_rate(lr)
            trainer.update(batch)
        for net in ("actor", "critic"):
            for p, q in zip(getattr(eager, net).parameters(), getattr(graph, net).parameters()):
                torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-5)
        if i == 4:
            assert graph._update_graph is not None
            checkpoint = str(tmp_path / "graph.pt")
            graph.save(checkpoint)
            graph = make(True)
            graph.load_checkpoint(checkpoint)
            assert graph.lr == pytest.approx(lr)
    assert graph._update_graph is not None
    for opt in (graph.actor_optimizer, graph.critic_optimizer):
        steps = [state["step"] for state in opt.state.values() if "step" in state]
        assert steps and all(int(step) == 9 for step in steps)
