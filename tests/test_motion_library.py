import math
from types import SimpleNamespace

import pytest
import torch

from msk_envs.envs.motion_library import TERMS, MotionLibrary
from msk_envs.train.inference import policy_from_checkpoint
from msk_envs.train.nets.gaussian_policy import GaussianPolicy


@pytest.fixture
def library():
    names = ["pelvis", "torso"] + [
        f"{b}_{s}" for s in ("l", "r") for b in ("humerus", "ulna", "hand", "femur", "tibia", "talus", "toes")
    ]
    env = SimpleNamespace(device="cpu", delta_t=0.01, body_id_lookup={b: i for i, b in enumerate(names)})

    def clip(n, start):
        q = torch.zeros(n, 8)
        q[:, 3] = 1
        q[:, 5] = 1
        q[:, 4] = start + torch.arange(n) * 0.01
        p = torch.zeros(n, len(names), 7)
        p[..., 6] = 1
        p[..., :3] = q[:, None, 4:7]
        v = torch.zeros(n, 7)
        v[:, 3] = 1
        vel = v[:, None, :6].expand(-1, len(names), -1).clone()
        return SimpleNamespace(last=n - 1, qpos=q, qvel=v, body_pose=p, body_velocity=vel)

    a, b = clip(91, 0), clip(5, 20)
    return MotionLibrary([a, b], env), a


def test_goal_clamping_and_translation(library):
    m, a = library
    for frame in (0, 89, 90, 91, 94):
        blocks = m.goal[frame, 48:-1].view(4, 57)
        steps = torch.arange(1, 5) * 20
        expected = steps.clamp_max(int(m.ends[frame]) - frame) * 0.01
        torch.testing.assert_close(blocks[:, 0], expected, atol=3e-6, rtol=1e-5)
        assert blocks[:, 1:9].count_nonzero() == 0
    assert m.goal[91, -1] == 0
    assert m.goal[89, -1].item() == pytest.approx(89 / 91)
    ids = m.sample(4096)
    assert (ids < m.ends[ids]).all()
    assert 0.44 < (ids >= 91).float().mean() < 0.56
    q = a.qpos.clone()
    obs = lambda: m.observe(q, a.qvel, torch.ones(len(q), 5), torch.arange(len(q)))
    original = obs()
    q[:, 4] += 22
    q[:, 6] -= 12
    torch.testing.assert_close(obs(), original)


def test_eight_terms_and_termination(library):
    m, a = library
    q, v, p, w = (x[:1].clone() for x in (a.qpos, a.qvel, a.body_pose, a.body_velocity))

    def score():
        return m.score(q, v, p, w, torch.tensor([0]))

    assert sum(TERMS[k][0] for k in TERMS) == pytest.approx(1.21)
    q[:, 3] = -1
    p[..., 6] = -1
    assert all(t.item() == pytest.approx(1.0) for t in score()[0].values())
    q[:, 4] = 0.3
    q[:, 7] = 0.2
    v[:, 3] += 0.4
    v[:, 6] += 0.5
    # One non-root site with a translation, rotation and two independent twists.
    p[:, 2, 0] += 0.6
    p[:, 2, 3:] = torch.tensor([0.0, 0.0, math.sin(0.2), math.cos(0.2)])
    w[:, 2, 2] = 2.0
    w[:, 2, 3] += 3.0
    terms, failed, pos = score()
    expected = dict(
        qpos=10 * (0.09 + 0.04) / 4,
        qvel=2 * (0.16 + 0.25) / 7,
        root_pos=10 * 0.09 / 3,
        root_vel=10 * 0.16 / 6,
        rpos=100 * 0.36 / 48,
        rquat=10 * 0.16 / 48,
        rvel_rot=0.1 * 4 / 48,
        rvel_lin=0.1 * 9 / 48,
    )
    for key, value in expected.items():
        assert terms["rew_" + key].item() == pytest.approx(math.exp(-value), abs=1e-6)
    assert pos.item() == pytest.approx(0.36 / 16)
    assert not failed.item()
    q[:, 4] = 1.01
    assert score()[1].item()
    q[:, 4] = 0
    q[:, 5] = 0.59
    assert score()[1].item()
    q[:, 5] = 1
    q[:, :4] = torch.tensor([0.0, math.sin(0.51), 0.0, math.cos(0.51)])
    assert score()[1].item()
    assert score()[0]["rew_qpos"].item() == pytest.approx(math.exp(-10 * (1.02 + 0.04 / 4)), rel=1e-5)


def test_generalist_checkpoint():
    # The original generalist checkpoints stored no layer widths beyond the first.
    actor = GaussianPolicy(16, 8, 4, (1024, 1024, 512), 2.0, -5.0,
                           norm_after_activation=True, log_std_mode="clamp", stable_tanh=True)
    torch.nn.init.constant_(actor.fc_mu[0].bias, -1.5)
    torch.nn.init.uniform_(actor.fc_mu[0].weight, -.001, .001)
    ck = dict(
        actor_state_dict=actor.state_dict(),
        obs_normalizer_state=None,
        args=dict(
            generalist=True,
            num_envs=4,
            actor_hidden_dim=1024,
            log_std_min=-5.0,
            log_std_max=2.0,
            use_tanh=True,
            use_layer_norm=True,
        ),
    )
    policy = policy_from_checkpoint(ck, deterministic=True)
    x = torch.randn(4, 16)
    torch.testing.assert_close(actor(x)[0], policy(x))
    assert 0.04 < ((policy(x) + 1) / 2).mean() < 0.06
