"""Test SAPO update directions at a fixed 30 Hz sprinterexp PPO checkpoint.

Run with the msk_envs root on PYTHONPATH. One process per output directory.
The two signs and baseline share initial states and (optionally) action noise.
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import warp as wp
from torch.nn.utils import clip_grad_norm_, parameters_to_vector

from msk_envs.envs import make_env
from msk_envs.envs.config import EnvConfigSprinterExp
from msk_envs.train.hyperparams import SprintConfig
from msk_envs.train.sapo import SAPOConfig, SAPOTrainer
from msk_envs.train.sapo.trainer import make_rollout


@torch.no_grad()
def assign(actor, vector):
    offset = 0
    for p in actor.parameters():
        p.copy_(vector[offset:offset + p.numel()].view_as(p))
        offset += p.numel()
    assert offset == vector.numel()


def directions(trainer, seed, horizon, critic, theta, windows):
    """First optimizer step from PPO, plus a norm-matched ascent direction."""
    env = trainer.rollout.env
    assign(trainer.actor, theta)
    trainer.actor_opt.state.clear()
    trainer.actor_opt.zero_grad(set_to_none=True)
    trainer.cfg.horizon = horizon
    torch.manual_seed(seed)
    env.reset()
    trainer.state = trainer.rollout.sim.state(env.d)
    stats = []
    saved_scale = trainer.value_scale
    if not critic:
        trainer.value_scale = 0.
    try:
        resets = 0
        for _ in range(windows):
            loss, batch = trainer.window(stats)
            (loss / windows).backward()
            resets = resets + batch[4].sum()
    finally:
        trainer.value_scale = saved_scale
    resets = resets.item()
    assert torch.stack(stats)[:, 3].sum() == 0
    params = list(trainer.actor.parameters())
    grad = -parameters_to_vector([p.grad for p in params])
    norm = clip_grad_norm_(params, trainer.actor_clip, error_if_nonfinite=True)
    trainer.actor_opt.step()
    adam = parameters_to_vector(params).detach() - theta
    assert torch.dot(grad, adam) > 0
    print("gradient", seed, horizon, critic, "resets", resets, "norm", norm.item(),
          "action_clip", torch.stack(stats)[:, 2].mean().item(),
          "adam_cosine", torch.nn.functional.cosine_similarity(grad, adam, dim=0).item(), flush=True)
    return grad, {"adam": adam, "gradient": grad * (adam.norm() / norm)}


@torch.no_grad()
def evaluate(env, trainer, args, reference=None):
    torch.manual_seed(args.eval_seed)
    x = env.reset()
    starts = x.clone()
    if reference is not None:
        assert torch.equal(reference, x), "Initial observations differ"
    rng = torch.Generator(device=x.device).manual_seed(args.eval_seed + 1)
    live = torch.ones(env.num_worlds, dtype=torch.bool, device=x.device)
    rewards, distances = [], []
    complete = torch.zeros_like(live)
    failures = torch.zeros_like(live)
    for _ in range(round(30 * env.max_episode_duration)):
        action = trainer.actor(trainer.normalize(x))
        if args.stochastic:
            noise = torch.randn(action.shape, device=x.device, generator=rng)
            action += noise * trainer.actor.log_std.exp()
        x, reward, term, timeout, info = env.step(action)
        rewards.append(torch.where(live, reward, 0.))
        distances.append(torch.where(live, info["raw_rewards"]["rew_vel"], 0.) / 30)
        complete |= live & timeout.bool() & ~term.bool()
        failures |= live & env.integration_failed.bool()
        live &= ~(term.bool() | timeout.bool())
    rewards = torch.stack(rewards)
    assert rewards.isfinite().all()
    assert not live.any()
    return starts, dict(reward=rewards.cpu().numpy(), distance=torch.stack(distances).sum(0).cpu().numpy(),
                        complete=complete.cpu().numpy(), failed=failures.cpu().numpy())


def main(args):
    cfg = SimpleNamespace(contact="baseline", transition_speed=.01, control_hz=30,
                          num_envs=256, horizon=6, min_step=1e-6,
                          lr=args.lr, gamma=.99, lam=.95, model="sprinterexp", init_ppo=args.checkpoint,
                          actor_clip=1., init_ppo_critic=True, critic_lr=1e-5, critic_mode=args.critic_mode)
    torch.manual_seed(1)
    trainer = SAPOTrainer(SAPOConfig.from_options(cfg), rollout=make_rollout(cfg))
    theta = parameters_to_vector(trainer.actor.parameters()).detach()
    native = SprintConfig(env_config=EnvConfigSprinterExp(integrator_min_step_size=1e-5))
    env = make_env(native.env_config, args.starts, torch.device("cuda:0"),
                   requires_visuals=False, cuda_graph=False)
    args.output.mkdir(parents=True, exist_ok=True)
    print(args, flush=True)
    starts, base = evaluate(env, trainer, args)
    np.savez_compressed(args.output / "baseline.npz", **base)
    print("baseline", base["reward"].sum(0).mean(), base["distance"].mean(), base["complete"].sum(),
          base["failed"].sum(), flush=True)
    with (args.output / "metrics.csv").open("w", newline="") as f:
        for case in args.cases:
            horizon, critic, method = case.split("-")
            h = int(horizon)
            assert critic in ("ppo", "none")
            for seed in args.seeds:
                grad, steps = directions(trainer, seed, h, critic == "ppo", theta, args.windows)
                step = steps[method]
                for scale in args.scales:
                    for sign in (1, -1):
                        candidate = theta + (sign * scale) * step
                        assign(trainer.actor, candidate)
                        _, data = evaluate(env, trainer, args, starts)
                        stem = f"{case}_{seed}_{scale}_{sign}"
                        np.savez_compressed(args.output / (stem + ".npz"), **data)
                        diff = data["reward"].astype(float) - base["reward"]
                        row = dict(case=case, seed=seed, scale=scale, sign=sign,
                                   predicted_surrogate=torch.dot(grad, candidate - theta).item(),
                                   delta_short=diff[:h].sum(0).mean(), delta_return=diff.sum(0).mean(),
                                   distance=data["distance"].mean(), completed=data["complete"].sum(),
                                   failures=data["failed"].sum(), file=stem + ".npz")
                        w = csv.DictWriter(f, fieldnames=row)
                        if not f.tell():
                            w.writeheader()
                        w.writerow(row)
                        f.flush()
                        print(stem, row["delta_short"], row["delta_return"], row["completed"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--windows", type=int, default=1, help="Average consecutive truncated gradients before Adam")
    p.add_argument("--starts", type=int, default=512)
    p.add_argument("--eval-seed", type=int, default=6301)
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33, 44])
    p.add_argument("--cases", nargs="+", default=["6-ppo-adam", "6-ppo-gradient", "6-none-adam",
                                                   "3-ppo-adam", "12-ppo-adam"])
    p.add_argument("--scales", type=float, nargs="+", default=[1., 10.])
    p.add_argument("--critic-mode", choices=("full", "detach-muscles", "velocity-only"), default="full")
    p.add_argument("--stochastic", action="store_true")
    wp.set_device("cuda:0")
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        main(p.parse_args())
