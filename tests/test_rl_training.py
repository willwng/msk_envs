from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from msk_envs.train.nets.buffer import SimpleReplayBuffer, collect_experience
from msk_envs.train.nets.normalizers import EmpiricalNormalization
from msk_envs.train.off_policy import OffPolicyTrainer
from msk_envs.train.ppo.rollout_storage import RolloutStorage
from msk_envs.train.ppo.trainer import PPOTrainer, PPOConfig
from msk_envs.train.utils import LoggingHelper, TensorAverageMeterDict


DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_streaming_variance(device):
    norm = EmpiricalNormalization(2, device)
    x = torch.arange(14., device=device).reshape(7, 2)
    for batch in x.split([1, 1, 5]):
        norm(batch)
    torch.testing.assert_close(norm.mean, x.mean(0))
    torch.testing.assert_close(norm.std, x.std(0, unbiased=False))


@pytest.mark.parametrize("device", DEVICES)
def test_replay_boundaries(device, monkeypatch):
    rb = SimpleReplayBuffer(2, 4, 1, 1, 3, .5, device)
    for i in range(1, 6):
        x = torch.full((2, 1), float(i), device=device)
        term = torch.tensor([False, i == 3], device=device)
        timeout = torch.tensor([i == 3, i == 3], device=device)
        collect_experience(rb, x, x, x + 1, x[:, 0], term, timeout, {"final_observation": -x})
        if i == 1:
            assert rb.sample(1)["next", "effective_n_steps"].tolist() == [1, 1]

    # Physical slots contain 5, 2, 3, 4. Step 3 ends both episodes.
    monkeypatch.setattr(torch, "randint", lambda high, size, device: torch.arange(4, device=device).expand(size))
    batch = rb.sample(4)["next"]
    assert batch["effective_n_steps"].tolist() == [1, 2, 1, 2] * 2
    assert batch["rewards"].tolist() == [5, 3.5, 3, 6.5] * 2
    assert batch["observations"].flatten().tolist() == [6, -3, -3, 6] * 2
    assert batch["dones"].tolist() == [0, 1, 1, 0] * 2
    assert batch["truncations"].tolist() == [0, 1, 1, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("frequency", [1, 4])
def test_updates_cover_worlds_and_keep_schedule(frequency):
    t = OffPolicyTrainer.__new__(OffPolicyTrainer)
    t.cfg = SimpleNamespace(num_envs=8, batch_size=16, num_updates=3, policy_frequency=frequency)
    t.rb = SimpleReplayBuffer(8, 2, 1, 1, 1, .99, "cpu")
    t.rb.ptr = 1
    t.rb.observations[:, 0, 0] = torch.arange(8.)
    t.obs_normalizer = EmpiricalNormalization(1, "cpu")
    t.normalize_obs(t.rb.observations[:, 0])
    t.logging_helper = MagicMock()
    t.training_metrics = TensorAverageMeterDict()
    t.actor_metrics = {}
    t.critic_updates = 0
    actors = []
    t.update_actor = lambda data: actors.append(t.critic_updates) or {}

    def critic(data):
        assert data["observations"].unique(return_counts=True)[1].tolist() == [2] * 8
        return {}

    t.update_critic = critic
    for _ in range(3):
        t._update()
    assert actors == list(range(frequency, 10, frequency))
    assert t.obs_normalizer.count == 8


@pytest.mark.parametrize("device", DEVICES)
def test_logging_tracks_recent_episodes_and_detaches(device):
    helper = LoggingHelper(None, ".", 60, 3, 10, device)
    rewards = torch.arange(60., device=device)
    with helper.record_collection_time():
        for done in [False, True, True]:
            helper.update_episode_stats(rewards, torch.full_like(rewards, done, dtype=torch.bool))
    helper._flush_stats()
    assert list(helper.rewbuffer) == (rewards[20:] * 2).tolist() + rewards.tolist()
    assert list(helper.lenbuffer) == [2.] * 40 + [1.] * 60
    assert helper.collection_time > 0
    meter = TensorAverageMeterDict()
    x = torch.tensor(3., device=device, requires_grad=True)
    meter.add({"loss": x, "other": 1.})
    x.detach().add_(2)
    meter.add({"loss": x})
    assert meter.get_metrics_and_clear() == {"loss": 4., "other": 1.}
    assert meter.get_metrics_and_clear() == {}


def test_ppo_episode_boundary_kl_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("msk_envs.train.ppo.trainer.make_logging_helper", lambda *a, **k: MagicMock())
    cfg = PPOConfig(num_envs=2, num_steps_per_env=1, num_learning_iterations=3, num_mini_batches=1,
                    gamma=.5, compile=False, actor_hidden_dims=[8], critic_hidden_dims=[8], optimizer="adamw")
    env = MagicMock(num_worlds=2, num_muscles=1)
    env.num_obs.return_value = 2
    env.num_actions.return_value = 1
    obs = torch.eye(2)
    env.reset.return_value = obs
    env.step.side_effect = [(obs, torch.full((2,), r), torch.full((2,), d), torch.zeros(2), {"raw_rewards": {}})
                            for r, d in [(2., False), (4., True), (8., False)]]
    trainer = PPOTrainer(cfg, env, None, None, torch.device("cpu"))
    trainer.train()
    assert trainer.reward_normalizer.G.tolist() == [8., 8.]
    assert trainer.reward_normalizer.G_rms.mean.item() == pytest.approx(5.)
    assert trainer.training_metrics.get_metrics_and_clear()["kl"] == pytest.approx(0., abs=1e-7)
    checkpoint = str(tmp_path / "ppo.pt")
    trainer.global_step = 2
    trainer.save(checkpoint)
    restored = PPOTrainer(cfg, env, None, None, torch.device("cpu"))
    assert restored.load_checkpoint(checkpoint) == 3
    assert restored.lr == trainer.lr


def test_ppo_minibatches_do_not_drop_samples():
    storage = RolloutStorage(5, 1, 1, 1, "cpu")
    storage.observations.view(-1).copy_(torch.arange(5.))
    batches = list(storage.mini_batch_generator(2, 1))
    assert torch.cat([b["observations"] for b in batches]).flatten().sort().values.tolist() == list(range(5))


@pytest.mark.parametrize("algo", ["td3", "sac", "qflex"])
def test_actor_update_leaves_critic_gradients_untouched(algo, monkeypatch):
    from msk_envs.train.qflex.trainer import QFlexConfig, QFlexTrainer
    from msk_envs.train.sac.trainer import SACConfig, SACTrainer
    from msk_envs.train.td3.trainer import TD3Config, TD3Trainer

    monkeypatch.setattr("msk_envs.train.off_policy.make_logging_helper", lambda *a, **k: MagicMock())
    cls, config = {"td3": (TD3Trainer, TD3Config), "sac": (SACTrainer, SACConfig),
                   "qflex": (QFlexTrainer, QFlexConfig)}[algo]
    cfg = config(num_envs=8, buffer_size=2, actor_hidden_dim=16, critic_hidden_dim=16, compile=False)
    if algo == "qflex":
        cfg.velocity_hidden_dim = 16
    else:
        cfg.amp = False
    env = MagicMock(action_range=(-1., 1.))
    env.num_obs.return_value = 4
    env.num_actions.return_value = 2
    trainer = cls(cfg, envs=env, eval_envs=None, paths=None, device=torch.device("cpu"))
    critic = trainer.critic if algo == "qflex" else trainer.qnet
    actor = trainer.reference if algo == "qflex" else trainer.actor
    before = [p.detach().clone() for p in actor.parameters()]
    trainer.update_actor({"observations": torch.randn(8, 4), "next": {"observations": torch.randn(8, 4)}})
    assert all(p.grad is None for p in critic.parameters())
    assert any(not torch.equal(old, p) for old, p in zip(before, actor.parameters()))
