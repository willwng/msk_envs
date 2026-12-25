from collections import namedtuple
from types import SimpleNamespace

import pytest
import torch

from msk_envs.train.sapo import SAPOConfig, SAPOTrainer
from msk_envs.train.sapo.trainer import SHAC, FrozenDamping, clip_actions, evaluate, make_rollout, reset_rows, td_lambda


def test_td_lambda_ends_traces_and_bootstraps_timeouts():
    rewards = torch.tensor([[1., 1.], [2., 2.], [100., 100.]])
    # At step 1 the first world falls, the second times out with value 4.
    values = torch.tensor([[3., 3.], [0., 4.], [6., 6.]])
    done = torch.tensor([[False, False], [True, True], [False, False]])
    got = td_lambda(rewards, values, done, gamma=.5, lam=.5)
    torch.testing.assert_close(got, torch.tensor([[2.25, 2.75], [2., 4.], [103., 103.]]))


def test_clip_before_parameter_reduction():
    grad = torch.tensor([[3., 4.], [1., 0.], [1e30, 0.], [torch.inf, 0.]])
    stats = []
    clipped = clip_actions(grad, stats)
    torch.testing.assert_close(clipped, torch.tensor([[3., 4.], [1., 0.], [10., 0.], [0., 0.]]))
    assert stats[0][-1] == 1


def test_partial_reset_keeps_other_world_clock():
    state = namedtuple("State", "q integrator_state")
    history = namedtuple("IntegratorState", "time step_size")
    old = state(torch.ones(2, 3), history(torch.tensor([1., 2.]), torch.tensor([.1, .2])))
    fresh = state(torch.zeros(2, 3), history(torch.zeros(2), torch.full((2,), .01)))
    merged = reset_rows(old, fresh, torch.tensor([True, False]))
    torch.testing.assert_close(merged.integrator_state.time, torch.tensor([0., 2.]))
    torch.testing.assert_close(merged.integrator_state.step_size, torch.tensor([.01, .2]))


def test_partial_reset_blocks_only_completed_world():
    state = namedtuple("State", "q contact")
    old = state(torch.ones(2, 3, requires_grad=True), torch.ones(2, 1, 3, requires_grad=True))
    fresh = state(torch.zeros_like(old.q), torch.zeros_like(old.contact))
    merged = reset_rows(old, fresh, torch.tensor([True, False]))
    (merged.q.sum() + merged.contact.sum()).backward()
    for item in old:
        assert (item.grad[0] == 0).all() and (item.grad[1] == 1).all()


def test_frozen_damping_preserves_forward_and_wrench_gradient():
    x = torch.tensor(2., requires_grad=True)
    forces = SimpleNamespace(evaluate=lambda x: (x.square(), None, x.pow(3)))
    force, _, damping = FrozenDamping(forces).evaluate(x)
    assert (force + damping).item() == 12.
    (force + damping).backward()
    assert x.grad.item() == 4.


def test_evaluate_counts_only_first_episode():
    obs = torch.zeros(2, 1)
    done = iter([[True, False], [False, True]])

    def step(action):
        return obs, torch.ones(2), torch.tensor(next(done)), torch.zeros(2), {
            "raw_rewards": {"rew_vel": torch.full((2,), 2.)}}

    env = SimpleNamespace(reset=lambda: obs, step=step, num_worlds=2, device="cpu", max_episode_duration=2.)
    result = evaluate(env, lambda x: x, 2, 1)
    assert result == dict(native_return=22.5, seconds=.75, distance_m=1.5, active_1s=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("hz,mode", [(30, "baseline"), (100, "baseline"), (30, "smooth"), (30, "detach")])
def test_sapo_window_and_checkpoint(hz, mode):
    pytest.importorskip("bolt.differentiable")
    import warp as wp
    from msk_envs.train.inference import policy_from_checkpoint

    torch.manual_seed(7)
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        args = SimpleNamespace(lr=3e-4, horizon=2, gamma=.99, lam=.95, control_hz=hz,
                               num_envs=4, contact=mode, transition_speed=.01)
        rollout = make_rollout(args)
        native = wp.to_torch(rollout.env.m.geom_transition_velocity)
        training = wp.to_torch(rollout.sim.model.geom_transition_velocity)
        assert (native < .01).any()
        torch.testing.assert_close(training, native.clamp_min(.01) if mode == "smooth" else native)
        assert rollout.env.m.opt.max_step_size == rollout.sim.model.opt.max_step_size == float("inf")
        trainer = SAPOTrainer(SAPOConfig.from_options(args), rollout=rollout)
        old = trainer.actor.fc_mu[0].weight.detach().clone()
        result = trainer.update()
        assert all(torch.isfinite(x) for x in result.values())
        assert not torch.equal(old, trainer.actor.fc_mu[0].weight)
        assert result["alpha"] != 1
        assert not any(x.requires_grad for x in trainer.state.tensors)
        assert trainer.state.integrator_state.time[0].item() == pytest.approx(2 / hz)
        rollout.env.max_episode_duration = 3.5 / hz
        result = trainer.update()
        assert result["resets"] == 4
        assert (trainer.state.integrator_state.time == 0).all()
        policy = policy_from_checkpoint(trainer.checkpoint(), deterministic=True).to(rollout.env.device)
        obs = rollout.observe(trainer.state)
        torch.testing.assert_close(policy(obs), trainer.ema(trainer.normalize(obs))[0])


@pytest.mark.parametrize("trainer_cls,limit", [(SAPOTrainer, 1.), (SAPOTrainer, float("inf")), (SHAC, 5.)])
def test_short_horizon_update(trainer_cls, limit):
    state = namedtuple("State", "q")
    q = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    env = SimpleNamespace(device="cpu", num_obs=lambda: 3, num_actions=lambda: 3,
                          delta_t=.01, num_worlds=4, num_muscles=3, reset=lambda: q, d=q)

    def advance(s, action):
        done = torch.zeros(4, dtype=torch.bool)
        return state(s.q + action), action.sum(-1), done, done

    rollout = SimpleNamespace(env=env, sim=SimpleNamespace(state=state), observe=lambda s: s.q,
                              advance=advance)
    args = SimpleNamespace(lr=3e-4, horizon=2, gamma=.99, lam=.95, control_hz=100,
                           contact="smooth", transition_speed=.01, actor_clip=limit)
    torch.manual_seed(7)
    trainer = trainer_cls(SAPOConfig.from_options(args), rollout=rollout)
    before = next(trainer.critics.parameters()).detach().clone()
    metrics = trainer.update()
    assert all(torch.isfinite(v) for v in metrics.values())
    grads = torch.cat([p.grad.flatten() for p in trainer.actor.parameters() if p.grad is not None])
    assert metrics["grad"] > 5
    assert grads.norm().item() == pytest.approx(min(metrics["grad"].item(), limit), rel=1e-5)
    checkpoint = trainer.checkpoint()
    assert checkpoint["algo"] == trainer_cls.algo
    assert checkpoint["args"]["actor_clip"] == limit
    if trainer_cls is SHAC:
        assert metrics["alpha"] == 0 and len(trainer.critics) == 1
        assert not hasattr(trainer, "alpha_opt")
        torch.testing.assert_close(trainer.training_reward(q, q), 100 * q)
        current = next(trainer.critics.parameters()).detach()
        target = next(trainer.target.parameters())
        assert not target.requires_grad and not torch.equal(before, current)
        torch.testing.assert_close(target, torch.lerp(before, current, .6))
    else:
        assert metrics["alpha"] > 0 and len(trainer.critics) == 2


@pytest.mark.parametrize("init_critic", [False, True, "nested"])
def test_ppo_warm_start_preserves_actions_and_normalization(tmp_path, init_critic):
    from msk_envs.train.nets.ppo_networks import PPOActor, PPOCritic
    from msk_envs.train.nets.normalizers import EmpiricalNormalization
    from msk_envs.train.inference import policy_from_checkpoint

    torch.manual_seed(17)
    q = torch.randn(8, 4)
    actor = PPOActor(4, 2, [16, 16], .2)
    normalizer = EmpiricalNormalization(4, "cpu", eps=.001)
    normalizer.update(q + 1.)
    ck = dict(actor_state_dict=actor.state_dict(), obs_normalizer_state=normalizer.state_dict(),
              args=dict(actor_hidden_dims=[16, 16], init_std=.2, activation="SiLU", learnable_std=True,
                        use_layer_norm=True, obs_norm_eps=.001, obs_norm_clip=1.5))
    if init_critic:
        from msk_envs.train.nets.normalizers import RewardNormalizer
        value = PPOCritic(4, [16, 16])
        norm = RewardNormalizer(.99, "cpu")
        norm.G_r_max.fill_(30.)
        ck.update(critic_state_dict=value.state_dict(), reward_normalizer_state=norm.stats_state_dict())
        if init_critic == "nested":
            ck["reward_normalizer_state"] = dict(G_r_max=norm.G_r_max, G_rms=norm.G_rms.state_dict())
        ck["args"].update(critic_hidden_dims=[16, 16], reward_normalization=True, gamma=.99,
                          reward_norm_g_max=10.)
    path = tmp_path / "ppo.pt"
    torch.save(ck, path)
    state = namedtuple("State", "q")
    env = SimpleNamespace(device="cpu", num_obs=lambda: 4, num_actions=lambda: 2,
                          delta_t=1/30, num_worlds=8, reset=lambda: q, d=q)

    def advance(s, action):
        done = torch.zeros(8, dtype=torch.bool)
        return state(s.q + action.repeat(1, 2)), action.sum(-1), done, done

    rollout = SimpleNamespace(env=env, sim=SimpleNamespace(state=state), observe=lambda s: s.q,
                              advance=advance)
    args = SimpleNamespace(init_ppo=path, init_ppo_critic=init_critic, lr=1e-5, horizon=2, gamma=.99, lam=.95, control_hz=30,
                           contact="baseline", transition_speed=.01)
    trainer = SAPOTrainer(SAPOConfig.from_options(args), rollout=rollout)
    if init_critic:
        assert trainer.value_scale == pytest.approx(300.)
        for net in trainer.critics:
            torch.testing.assert_close(net(q).squeeze(-1), value(q))
    expected = policy_from_checkpoint(ck, deterministic=True)(q)
    torch.testing.assert_close(trainer.actor(trainer.normalize(q)), expected, rtol=0, atol=0)
    torch.testing.assert_close(policy_from_checkpoint(trainer.checkpoint(), True)(q), expected, rtol=0, atol=0)
    assert trainer.normalize(q.clone().requires_grad_()).requires_grad
    action, logp = trainer.sample_action(trainer.normalize(q))
    action.register_hook(torch.zeros_like)
    # Suppress all simulator derivatives. Entropy must still be independent of the Gaussian mean.
    mean_grad, std_grad = torch.autograd.grad(
        logp.mean() + action.sum(), (trainer.actor.actor[-1].bias, trainer.actor.log_std))
    torch.testing.assert_close(mean_grad, torch.zeros_like(mean_grad), atol=1e-6, rtol=0)
    torch.testing.assert_close(std_grad, -torch.ones_like(std_grad))
    metrics = trainer.update()
    assert torch.isfinite(metrics["grad"]) and metrics["grad"] > 0
    assert not torch.equal(trainer.actor.actor[-1].weight, actor.actor[-1].weight)
    torch.testing.assert_close(trainer.normalizer.state_dict(), normalizer.state_dict())



@pytest.mark.parametrize("mode,first", [
    ("full", 0), ("kinematics", 5), ("detach-muscles", 4), ("velocity-only", 8)
])
def test_sprint_critic_paths(mode, first):
    from msk_envs.train.sapo.trainer import critic_input

    x = torch.randn(2, 4, 11, requires_grad=True)
    y = critic_input(x, mode, n_kinematic=6, n_velocity=3, n_muscles=2)
    expected = x[..., 5:] if mode == "kinematics" else x
    torch.testing.assert_close(y, expected)
    y.sum().backward()
    assert (x.grad[..., :first] == 0).all() and (x.grad[..., first:] == 1).all()
    torch.testing.assert_close(critic_input(x.detach(), mode, 6, 3, 2), expected.detach())


def test_weighted_trace_stops_at_reset():
    rewards = torch.tensor([[1.], [2.], [100.]])
    values = torch.tensor([[3.], [4.], [6.]])
    done = torch.tensor([[False], [True], [False]])
    discounts = torch.tensor([[.25], [.5], [0.]])
    got = td_lambda(rewards, values, done, discounts, 1.)
    torch.testing.assert_close(got, torch.tensor([[2.], [4.], [100.]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("mode", ["full", "kinematics", "detach-muscles", "velocity-only"])
def test_analytical_sprint_update(mode):
    pytest.importorskip("bolt.differentiable")
    import warp as wp
    from msk_envs.train.sapo.trainer import AnalyticalActorCritic

    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        args = SimpleNamespace(lr=3e-4, horizon=2, gamma=.99, lam=.95, control_hz=100, num_envs=4,
                               contact="smooth", transition_speed=.01, critic_mode=mode)
        trainer = AnalyticalActorCritic(SAPOConfig.from_options(args), rollout=make_rollout(args))
        assert len(trainer.critics) == 1 and trainer.bootstrap_critics() is trainer.critics
        assert trainer.critics[0][0].out_features == 256 and trainer.critics[0][3].out_features == 128
        metrics = trainer.update()
        assert all(torch.isfinite(x) for x in metrics.values())
        assert metrics["alpha"] == 0 and metrics["grad"] > 0
        p = next(trainer.critics.parameters())
        assert trainer.value_opt.state[p]["step"].item() == 20
        assert trainer.checkpoint()["args"]["critic_mode"] == mode

def test_sapo_shared_config_and_checkpoint(tmp_path, monkeypatch):
    import sys
    from msk_envs.train.common import RunPaths
    from msk_envs.train.hyperparams import algo_config, get_args
    from msk_envs.train.inference import policy_from_checkpoint
    from msk_envs.train.train import TRAINERS

    monkeypatch.chdir(tmp_path)
    library = tmp_path / "motions.txt"
    library.write_text("# Training split\nforward.npz\nturn.npz\n")
    monkeypatch.setattr(sys, "argv", [
        "train", "imitation", "--algo", "sapo", "--library", str(library), "--disable-wandb",
        "--sapo-config.num-envs", "4", "--sapo-config.num-learning-iterations", "1",
        "--sapo-config.horizon", "2", "--sapo-config.actor-hidden-dims", "32", "16",
        "--sapo-config.critic-hidden-dims", "12", "8", "4",
    ])
    args = get_args()
    cfg = algo_config(args)
    assert TRAINERS[args.algo] is SAPOTrainer
    assert args.env_config.references == ("forward.npz", "turn.npz")
    assert cfg.actor_hidden_dims == (32, 16)
    assert cfg.norm_after_activation and cfg.log_std_mode == "clamp"
    state = namedtuple("State", "q")
    q = torch.randn(4, 3)
    env = SimpleNamespace(device=torch.device("cpu"), delta_t=.01, num_worlds=4, num_muscles=3,
                          num_obs=lambda: 3, num_actions=lambda: 3, reset=lambda: q, d=q)

    def advance(s, action):
        done = torch.zeros(4, dtype=torch.bool)
        return state(s.q + action), action.sum(-1), done, done

    rollout = SimpleNamespace(env=env, sim=SimpleNamespace(state=state), observe=lambda s: s.q,
                              advance=advance)
    paths = RunPaths("test")
    trainer = SAPOTrainer(cfg, paths=paths, rollout=rollout)
    assert [m.out_features for m in trainer.critics[0] if isinstance(m, torch.nn.Linear)] == [12, 8, 4, 1]
    trainer.train()
    ck = torch.load(paths.checkpoint(1), weights_only=True, map_location="cpu")
    assert "generalist" not in ck["args"]
    assert ck["args"]["actor_hidden_dims"] == (32, 16)
    policy = policy_from_checkpoint(ck, deterministic=True)
    assert policy.algo == "sapo"
    torch.testing.assert_close(policy(q), trainer.ema(trainer.normalize(q))[0])


def test_sapo_cli_defaults_and_validation(monkeypatch):
    import sys
    from msk_envs.train.hyperparams import get_args
    monkeypatch.setattr(sys, "argv", ["train", "sprint", "--algo", "sapo", "env-config:sprinter"])
    cfg = get_args().sapo_config
    assert cfg.actor_hidden_dims == (512, 256, 128)
    assert not cfg.norm_after_activation
    cfg.critic_batches = 5
    with pytest.raises(ValueError, match="divide evenly"):
        cfg.validate()
