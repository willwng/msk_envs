from contextlib import nullcontext
from unittest.mock import MagicMock, call

import pytest
import torch
from msk_envs.train import off_policy
from msk_envs.train.nets.buffer import SimpleReplayBuffer
from msk_envs.train.td3.config import TD3Config


@pytest.mark.parametrize("asynchronous", [False, True])
def test_replay_handoff(monkeypatch, asynchronous):
    """Exercise the training loop with CPU tensors and a simulator that reuses its output."""
    learner, simulation = MagicMock(), MagicMock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: learner)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: simulation)
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    monkeypatch.setattr(off_policy.wp, "stream_from_torch", lambda stream: stream)
    monkeypatch.setattr(off_policy.wp, "ScopedStream", nullcontext)
    monkeypatch.setattr(off_policy, "mark_step", lambda: None)

    trainer = MagicMock(
        global_step=0, include_final_step=False, device=torch.device("cuda")
    )
    trainer.cfg = TD3Config(
        async_training=asynchronous, num_learning_iterations=5, learning_starts=2
    )
    trainer.cfg.eval_freq = 3
    trainer.cfg.record_fps = 120.0
    evaluate = MagicMock()
    monkeypatch.setattr(off_policy, "evaluate_policy", evaluate)
    trainer.rb = SimpleReplayBuffer(1, 5, 1, 1, 1, 0.99, torch.device("cpu"))
    env = trainer.envs
    state = torch.zeros(1, 1)
    env.reset.return_value = state if asynchronous else state.clone()
    inputs, updates = [], []

    def explore(obs, dones):
        inputs.append(obs.data_ptr())
        return obs.clone()

    def finish():
        state.add_(1)
        done = state[:, 0] == 3
        obs = state if asynchronous else state.clone()
        return (
            obs,
            torch.ones(1),
            done,
            torch.zeros_like(done),
            {"final_observation": -state},
        )

    trainer.normalize_obs.side_effect = lambda obs: obs
    trainer.explore.side_effect = explore
    trainer._update.side_effect = lambda: updates.append(
        (trainer.rb.ptr, env.launch_sim_step.call_count - env.post_sim_step.call_count)
    )
    env.step.side_effect = lambda actions: finish()
    env.post_sim_step.side_effect = finish
    off_policy.OffPolicyTrainer.train(trainer)

    evaluate.assert_called_once()
    assert evaluate.call_args.kwargs["delta_t_log"] == 1 / 120
    assert trainer.rb.ptr == trainer.global_step == 5
    assert trainer.rb.observations.flatten().tolist() == [0, 1, 2, 3, 4]
    assert trainer.rb.next_observations.flatten().tolist() == [1, 2, -3, 4, 5]
    if asynchronous:
        assert inputs[0] != inputs[1] and inputs[2:] == inputs[:-2]
        assert updates == [(2, 0), (2, 1), (3, 1), (4, 1)]
        assert env.launch_sim_step.call_args_list == [call(synchronize=False)] * 5
        assert simulation.wait_stream.call_args_list == [call(learner)] * 5
        assert learner.wait_stream.call_args_list == [call(simulation)] * 5
    else:
        assert updates == [(2, 0), (3, 0), (4, 0), (5, 0)]
        assert env.step.call_count == 5
        simulation.wait_stream.assert_not_called()
