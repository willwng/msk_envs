import random
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from msk_envs.train.ppo import PPOConfig, PPOTrainer
from msk_envs.train.ppo.evaluation import evaluation_rng, score_policy


def test_score_first_episode_only():
    env = MagicMock(num_worlds=2, max_episode_duration=3, delta_t=1)
    obs = torch.zeros(2, 4)
    env.reset.return_value = obs
    env.step.side_effect = [
        (obs, torch.tensor(rewards), torch.tensor(term), torch.tensor(timeout),
         {"raw_rewards": {"rew_vel": torch.tensor(speed)}})
        for rewards, term, timeout, speed in [
            ([2., 4.], [1, 0], [0, 0], [2., 4.]),
            ([99., 2.], [0, 0], [0, 0], [99., 6.]),
            ([99., 3.], [0, 0], [0, 1], [99., 8.]),
        ]
    ]
    assert score_policy(env, lambda x: x) == {
        "return": 5.5, "length": 2., "velocity": 4., "full_length": .5,
    }


def test_evaluation_preserves_random_streams_on_error():
    def draw():
        return random.random(), np.random.rand(), torch.rand(()).item()

    device = torch.device("cpu")
    with evaluation_rng(device, 123):
        expected = draw(), draw()
    with evaluation_rng(device, 123):
        assert draw() == expected[0]
        with pytest.raises(ValueError), evaluation_rng(device, 997):
            value = draw()
            raise ValueError()
        with evaluation_rng(device, 997):
            assert draw() == value
        assert draw() == expected[1]


def test_score_and_record_are_independent(monkeypatch):
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.cfg = PPOConfig()
    trainer.actor = torch.nn.Identity()
    trainer.device = torch.device("cpu")
    trainer.eval_envs = MagicMock(delta_t=1/30)
    trainer.cfg.record_fps = 60.0
    trainer.envs = trainer.paths = None
    trainer.logging_helper = SimpleNamespace(writer=MagicMock())
    trainer.global_step = 100
    score = MagicMock(return_value={"return": 1., "length": 2.})
    record = MagicMock(return_value=(1., 2.))
    monkeypatch.setattr("msk_envs.train.ppo.trainer.score_policy", score)
    monkeypatch.setattr("msk_envs.train.ppo.trainer.evaluate_policy", record)
    assert trainer.evaluate() == (1., 2.)
    record.assert_not_called()
    assert trainer.actor.training
    trainer.actor.eval()
    trainer.evaluate(record=True)
    score.assert_called_once()
    assert not trainer.actor.training
    assert record.call_args.kwargs == {"delta_t_log": 1/60, "analytics": False}


def test_ppo_eval_uses_mean_actions_and_frozen_normalizer():
    trainer = PPOTrainer.__new__(PPOTrainer)
    trainer.cfg = PPOConfig()
    trainer.actor = torch.nn.Identity()
    trainer.normalize = MagicMock(side_effect=lambda x, update: x + 1)
    trainer.device = torch.device("cpu")
    trainer.eval_envs = MagicMock(delta_t=1, max_episode_duration=1, num_worlds=1)
    obs = torch.zeros(1, 1)
    trainer.eval_envs.reset.return_value = obs
    trainer.eval_envs.step.return_value = (obs, torch.tensor([1.]), torch.zeros(1), torch.ones(1),
                                           {"raw_rewards": {}})
    trainer.envs = None
    trainer.logging_helper = SimpleNamespace(writer=MagicMock())
    trainer.global_step = 100
    assert trainer.evaluate() == (1., 1.)
    trainer.normalize.assert_called_once_with(obs, update=False)
    torch.testing.assert_close(trainer.eval_envs.step.call_args.args[0], obs + 1)
