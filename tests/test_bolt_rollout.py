from unittest.mock import MagicMock

import pytest
import torch

pytest.importorskip("bolt")
from msk_envs.envs.base import MSKEnv
from msk_envs.recording.logged_sim import LoggedSim
from msk_envs.trajectory_io import trajectory_fps


def test_control_interval_is_one_rollout(monkeypatch):
    env = MagicMock(cuda_graph=False, delta_t_sim=.001, sim_steps_per_env_step=8)
    rollout = MagicMock()
    monkeypatch.setattr("bolt.rollout", rollout)
    MSKEnv.launch_sim_step(env, synchronize=False)
    rollout.assert_called_once_with(env.m, env.d, dt=.001, nstep=8)


@pytest.mark.parametrize("fps, adaptive", [(30, True), (100, True), (10, True), (100, False), (120, False), (24, True),
                                    (24, False), (60, False)])
def test_recording_schedule_and_terminal_reward(fps, adaptive):
    env = MagicMock(delta_t=1 / 30, delta_t_sim=1 / 3000, sim_steps_per_env_step=100)
    if fps == 60 and not adaptive:
        # Use a control period with an integral number of physics steps.
        env.delta_t_sim = 1 / 3030
        env.sim_steps_per_env_step = 101
    env.get_rewards.return_value = torch.ones(1)
    env.get_scaled_reward_dict.return_value = {}
    sim = LoggedSim.__new__(LoggedSim)
    sim.envs = env
    sim.n_worlds = 1
    sim.finished = torch.zeros(1, dtype=torch.bool)
    sim.is_adaptive = adaptive
    sim.delta_t_log = 1 / fps
    sim.frames_logged = 0
    sim.curr_sim_step = sim.curr_policy_step = 0
    sim.rewards = torch.zeros(1, 300)
    sim.episode_length = torch.zeros(1, dtype=torch.int32)
    sim.reward_data = [[]]
    sim.perform_post = MagicMock()
    times, frames = [], []

    def record(dt, nstep, log):
        assert dt > 1e-6
        times.append(dt * nstep)
        if log:
            frames.append(sum(times))

    sim.perform_step = record
    for i in range(300):
        env.rl_step.return_value = (None, torch.ones(1), torch.zeros(1), torch.tensor([i == 299]), {})
        sim.step(None)
        assert sum(times) == pytest.approx((i + 1) / 30, abs=1e-10)
    assert env.pre_sim_step.call_count == 300
    tolerance = 1e-10 if adaptive else env.delta_t_sim / 2 + 1e-10
    assert frames == pytest.approx([i / fps for i in range(1, 10 * fps + 1)], abs=tolerance)
    assert trajectory_fps([{"time": t} for t in [0, *frames]]) == pytest.approx(fps)
    assert sim.get_episode_length_mean() == 300
    assert sim.get_rewards_mean() == 300
    assert len(sim.reward_data[0]) == 300
