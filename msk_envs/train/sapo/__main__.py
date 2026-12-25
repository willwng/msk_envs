"""Standalone sprint experiments with SAPO, SHAC or survival weighting."""

import argparse
import time
from pathlib import Path

import torch

from .config import SAPOConfig
from .trainer import CRITIC_MODES, TRAINERS, evaluate, make_rollout


def train(args):
    from msk_envs.train.inference import policy_from_checkpoint

    torch.manual_seed(args.seed)
    rollout = make_rollout(args)
    cfg = SAPOConfig.from_options(args)
    trainer = TRAINERS[args.algo](cfg, rollout=rollout)

    def report(update):
        with torch.random.fork_rng(devices=[0]):
            policy = policy_from_checkpoint(trainer.checkpoint(), deterministic=True).to(rollout.env.device)
            result = evaluate(rollout.env, policy, args.control_hz, args.eval_seed)
            print(f"eval={update}", " ".join(f"{k}={v:.7g}" for k, v in result.items()))

    report(0)
    for i in range(1, args.updates + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        metrics = trainer.update()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(f"update={i} update_s={elapsed:.6f}", " ".join(f"{k}={v.item():.6g}" for k, v in metrics.items()))
        if args.eval_every and i % args.eval_every == 0 and i != args.updates:
            report(i)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(trainer.checkpoint(), args.output)
    report(args.updates)


if __name__ == "__main__":
    import warp as wp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sprinter", "sprinterexp"), default="sprinter")
    parser.add_argument("--min-step", type=float, help="Override the model's adaptive minimum step")
    parser.add_argument("--init-ppo-critic", action="store_true", help="Seed value networks from PPO as well")
    parser.add_argument("--critic-mode", choices=CRITIC_MODES, default="full")
    parser.add_argument("--critic-lr", type=float, default=1e-3)
    parser.add_argument("--init-ppo", type=Path, help="Initialize the actor and freeze PPO observation statistics")
    parser.add_argument("--algo", choices=tuple(TRAINERS), default="sapo")
    parser.add_argument("--actor-clip", type=float, default=1.0, help="Global actor norm limit, inf disables it")
    parser.add_argument("--contact", choices=("baseline", "smooth", "detach"), default="baseline")
    parser.add_argument("--transition-speed", type=float, default=0.01, help="Minimum m/s in smooth mode")
    parser.add_argument("--eval-every", type=int, default=0, help="Updates between intermediate evaluations")
    parser.add_argument("--eval-seed", type=int, default=987)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--control-hz", type=int, choices=(30, 100), default=30)
    parser.add_argument("--updates", type=int, default=35)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lam", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.init_ppo_critic and not args.init_ppo:
        parser.error("--init-ppo-critic requires --init-ppo")
    if args.output is None:
        args.output = Path(f"models/sprint_{args.algo}.pt")
    if args.min_step is not None and not 0 < args.min_step < float("inf"):
        parser.error("min-step must be positive and finite")
    if not args.actor_clip > 0:
        parser.error("actor-clip must be positive or inf")
    if min(args.num_envs, args.horizon, args.updates) <= 0:
        parser.error("Positive counts required")
    if not (0 <= args.gamma <= 1 and 0 <= args.lam <= 1):
        parser.error("gamma and lam must be in [0, 1]")
    if not 0 < args.transition_speed < float("inf") or args.eval_every < 0:
        parser.error("transition-speed must be positive and finite, eval-every must be nonnegative")
    wp.set_device("cuda:0")
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        train(args)
