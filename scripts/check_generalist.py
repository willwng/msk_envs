"""Check Bolt's mapped site math against DiffNeuSim's Torch implementation on identical states.

Add diffneusim and diffneusim-experiments checkouts to PYTHONPATH before running.
This isolates goals and rewards from differences in skeletons and dynamics.
"""

import argparse
from types import SimpleNamespace

import numpy as np
import torch
from diffneusim.model.monitor import _quat_rotate
from diffneusim_experiments.rl.imitation import ImitationTask

from msk_envs.envs.motion_library import MotionLibrary


def convert(q, v, pose, vel):
    # Input is Bolt xyzw, world velocities. DiffNeuSim uses wxyz and body-frame root velocities.
    quat = pose[..., [6, 3, 4, 5]].permute(1, 2, 0)
    pos = pose[..., :3].permute(1, 2, 0)
    twist = vel.permute(1, 2, 0)
    tw = [(x[3:], x[:3]) for x in twist]
    rot = q[:, [3, 0, 1, 2]].T
    inv = torch.cat((rot[:1], -rot[1:]))
    qd = torch.cat((_quat_rotate(inv, v[:, :3].T), _quat_rotate(inv, v[:, 3:6].T), v[:, 6:].T))
    return torch.cat((q[:, 4:7].T, rot, q[:, 7:].T)), qd, pos, quat, tw


def check(path):
    with np.load(path) as data:
        clip = SimpleNamespace(
            last=len(data["time"]) - 1,
            **{
                k: torch.tensor(data[k], dtype=torch.float32)
                for k in ("qpos", "qvel", "body_pose", "body_velocity")
            },
        )
        env = SimpleNamespace(
            device="cpu", delta_t=0.01, body_id_lookup={k: i for i, k in enumerate(data["body_names"])}
        )
    m = MotionLibrary([clip], env)
    t = ImitationTask.__new__(ImitationTask)
    t._mm_body = m.ids.tolist()
    t._mm_spos = m.offset.T.unsqueeze(-1)
    t._mm_squat = torch.zeros(4, len(t._mm_body), 1)
    t._mm_squat[0] = 1
    t._mm_root_body = env.body_id_lookup["pelvis"]
    t._mm_root_va = 0
    t._mm_q_scalar = [0, 1, 2, *range(7, m.qpos.shape[1])]
    t._mm_qd_rest = list(range(6, m.qvel.shape[1]))
    t.m = SimpleNamespace(quat_blocks=[(3, 4)])
    t._mm_tw_bodies = t._mm_body
    q, v, p, r, tw = convert(m.qpos, m.qvel, clip.body_pose, clip.body_velocity)
    keys = ("rpos", "rrot", "ang", "lin")
    t._mm_ref = dict(zip(keys, t._mm_sites(p, r, tw)))
    t._mm_ref.update(root_p=p[1], root_q=r[1], root_vw=_quat_rotate(r[1], v[3:6]))
    n = len(m.qpos)
    i = torch.arange(n)
    t.clip_id = torch.zeros(n, dtype=torch.long)
    t.clip_T = torch.tensor([n])
    t.clip_start = torch.tensor([0])
    t._mm_goal_steps = torch.arange(1, t.MM_LOOKAHEAD) * t.MM_STRIDE
    t._mm_goal_rpos = t._mm_ref["rpos"].permute(2, 0, 1).reshape(n, -1)
    t._mm_goal_root_p = p[1].T
    t._mm_goal_root_qvel = torch.cat((t._mm_ref["root_vw"], v[:3])).T
    goal = t.mimic_goal_obs(i / n)
    torch.testing.assert_close(m.goal, goal, rtol=1e-5, atol=1e-5)
    # Compare mismatched frames so all terms have nonzero errors.
    j = (i + 7) % n
    actual = [x[j].clone().requires_grad_() for x in (m.qpos, m.qvel, clip.body_pose, clip.body_velocity)]
    # Pelvis pose and free coordinates are the same DOFs. Link them as FK does.
    state = [x.clone() for x in actual]
    state[2][:, t._mm_root_body] = torch.cat((state[0][:, 4:7], state[0][:, :4]), -1)
    state[3][:, t._mm_root_body] = state[1][:, :6]
    a, b, c, d, tw = convert(*state)
    t.monitor = SimpleNamespace(body_twists_from_poses=lambda *args: tw)
    t._mm_compile = False
    expected, errors, *_ = t._mimic_core(a, b, q, v, c, d, i, i, torch.zeros(n))
    terms, _, _ = m.score(*state, i)
    total = 0
    for key, weight, beta in t.MM_TERMS:
        torch.testing.assert_close(terms["rew_" + key], torch.exp(-beta * errors[key]), atol=2e-5, rtol=1e-5)
        total = total + weight * terms["rew_" + key]
    torch.testing.assert_close(total, expected, atol=2e-5, rtol=1e-5)

    # Different forms of the same unit rotation can differ along the quaternion normal.
    def tangent(g, x):
        return g - x * (g * x).sum(-1, keepdim=True)

    def derivatives(val):
        dq, dv, dp, dw = torch.autograd.grad(val.sum(), actual, retain_graph=True)
        return torch.cat(
            [
                x.flatten()
                for x in (
                    tangent(dq[:, :4], actual[0][:, :4]),
                    dq[:, 4:],
                    dv,
                    dp[..., :3],
                    tangent(dp[..., 3:], actual[2][..., 3:]),
                    dw,
                )
            ]
        )

    grad, ref = derivatives(total), derivatives(expected)
    rel = (grad - ref).norm() / ref.norm()
    print(
        path,
        n,
        "goal max",
        float((m.goal - goal).abs().max()),
        "reward max",
        float((total - expected).detach().abs().max()),
        "gradient relative L2",
        float(rel.detach()),
    )
    assert rel < 1e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", nargs="+")
    for path in parser.parse_args().references:
        check(path)
