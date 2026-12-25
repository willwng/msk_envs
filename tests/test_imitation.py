from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from msk_envs.envs.config import EnvConfigImitation
from msk_envs.envs.imitation import Motion


def test_reference(tmp_path):
    bodies = ["ground", "pelvis", "torso"] + [
        f"{b}_{s}" for s in ("r", "l") for b in ("femur", "tibia", "calcn", "toes", "humerus", "ulna", "hand")
    ]
    env = SimpleNamespace(
        device="cpu",
        root_id=1,
        num_bodies=len(bodies),
        num_qpos=8,
        num_dofs=7,
        delta_t=0.01,
        body_id_lookup={b: i for i, b in enumerate(bodies)},
        qpos_id_lookup={str(i): i for i in range(8)},
        dof_id_lookup={str(i): i for i in range(7)},
    )
    path = tmp_path / "trial.npz"
    pose = np.zeros((3, len(bodies), 7))
    pose[..., 6] = 1
    q = np.zeros((3, 8))
    q[:, 3] = 1
    q[:, 4] = np.arange(3)
    np.savez(
        path,
        time=np.arange(3) * 0.01,
        body_names=bodies,
        qpos_names=list(env.qpos_id_lookup),
        dof_names=list(env.dof_id_lookup),
        qpos=q,
        qvel=np.zeros((3, 7)),
        body_pose=pose,
    )
    ref = Motion(path, env)
    idx = torch.arange(3)
    flipped = ref.body_pose.clone()
    flipped[..., 3:] *= -1
    errors = ref.errors(ref.qpos, ref.qvel, flipped, idx)
    for term in ref.rewards(errors).values():
        torch.testing.assert_close(term, torch.ones(3))
    features = ref.features(ref.qpos, idx)
    torch.testing.assert_close(features[:, 0], torch.tensor([0.0, 0.5, 1.0]))
    torch.testing.assert_close(features[:, 5], torch.tensor([1.0, 1.0, 0.0]))
    env.delta_t = 0.02
    with pytest.raises(ValueError, match="control rate"):
        Motion(path, env)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Requires CUDA and the local sprinter reference",
)
@pytest.mark.parametrize(
    "path",
    [
        Path(EnvConfigImitation.reference).with_name(f"run{speed}cms.npz")
        for speed in ("0350", "0500", "0700", "0900")
    ]
    + [Path("models/motion_references") / f"{name}.npz" for name in ("walking1", "squats1", "DJ1")],
)
def test_all_starts_and_gradients(path):
    if not path.exists():
        pytest.skip(f"Missing local reference {path}")
    with np.load(path, allow_pickle=False) as clip:
        starts = len(clip["time"]) - 1

    import warp as wp

    from msk_envs.envs import make_env
    from msk_envs.train.bptt import ImitationRollout

    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        config = EnvConfigImitation(reference=str(path))
        env = make_env(config, starts, torch.device("cuda:0"), False, False)
        env.start_frames = torch.arange(env.num_worlds, device=env.device)
        obs = env.reset()
        assert not env.failure(env.joint_positions, env.body_positions, env.body_rotations).any()
        env._compute_raw_reward_dict()
        torch.testing.assert_close(env.get_rewards(), torch.full((starts,), 0.01, device=env.device))
        rollout = ImitationRollout(env)
        assert env.m.opt.max_step_size == rollout.sim.model.opt.max_step_size == float("inf")
        state = rollout.sim.state(env.d)
        torch.testing.assert_close(rollout.observe(state), obs, atol=1e-6, rtol=1e-5)
        action = torch.zeros_like(env.get_blank_actions(), requires_grad=True)
        state, reward, done, _ = rollout.advance(state, action)
        reward.sum().backward()
        assert action.grad.isfinite().all() and action.grad.norm() > 0
        env.frame = env.start_frames.clone()
        env.start_frames = torch.zeros_like(env.frame)
        _, native, term, trunc, info = env.step(action.detach())
        # Native and differentiable adaptive steps can diverge slightly near contact.
        torch.testing.assert_close(reward, native, atol=1.5e-5, rtol=1e-4)
        torch.testing.assert_close(done, term.bool())
        assert not trunc.any() and done.sum() == 1 and done[-1]
        assert env.frame[-1] == 0 and env.frame[-2] == starts - 1
        assert info["final_observation"][-1, -64].item() == pytest.approx(1.0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_generalist_native_and_adjoint():
    import warp as wp
    from msk_envs.envs import make_env
    from msk_envs.train.bptt import ImitationRollout

    paths = ("models/motion_references/walking1.npz", "models/sprint_references/run0500cms.npz")
    if not all(Path(p).exists() for p in paths):
        pytest.skip("Missing local motion library")
    with wp.ScopedDevice("cuda:0"), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        env = make_env(
            EnvConfigImitation(generalist=True, references=paths, default_activation=0.05),
            64,
            torch.device("cuda:0"),
            False,
            False,
        )
        m = env.motion
        starts = torch.cat(
            [torch.linspace(a, a + n - 2, 32, device=env.device).long() for a, n in zip(m.offsets, m.lengths)]
        )
        env.start_frames = starts
        obs = env.reset()
        assert m.goal.shape[1] == 277
        env._compute_raw_reward_dict()
        torch.testing.assert_close(
            env.get_rewards(), torch.full((64,), 0.0121, device=env.device), atol=1e-6, rtol=1e-4
        )
        rollout = ImitationRollout(env)
        assert env.m.opt.max_step_size == rollout.sim.model.opt.max_step_size == float("inf")
        state = rollout.sim.state(env.d)
        torch.testing.assert_close(obs, rollout.observe(state), atol=1e-6, rtol=1e-5)
        act = torch.full_like(env.get_blank_actions(), -0.9, requires_grad=True)
        state, reward, done, _ = rollout.advance(state, act)
        reward.sum().backward()
        assert act.grad.isfinite().all() and act.grad.norm() > 0
        env.frame = starts.clone()
        _, native, term, _, info = env.step(act.detach())
        torch.testing.assert_close(native, reward, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(done, term.bool())
        assert done.sum() == 2 and done[31] and done[63]
        assert torch.equal(env.frame[done], starts[done])
        torch.testing.assert_close(info["final_observation"][done, -277:], m.goal[starts[done] + 1])
