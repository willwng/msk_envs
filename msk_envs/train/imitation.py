"""Train or evaluate a sprinter on reference motions with the native PPO or differentiable SAPO trainer."""

import argparse
import json
import time
from pathlib import Path

import torch
import warp as wp

from msk_envs.envs import make_env
from msk_envs.envs.config import EnvConfigImitation
from msk_envs.train.hyperparams import read_library
from msk_envs.train.common import RunPaths, module_state
from msk_envs.train.inference import load_policy
from msk_envs.train.ppo.config import PPOConfig
from msk_envs.train.ppo.trainer import PPOTrainer
from msk_envs.train.sapo import SAPOConfig, SAPOTrainer


@torch.no_grad()
def evaluate(env, policy, *, library=None):
    """Frame zero and equally spaced starts. Failed episodes earn zero for all remaining frames."""
    if library is None and env.generalist and len(env.motion.lengths) != 1:
        raise ValueError("Evaluate one reference at a time")
    last = env.motion.last
    if library is None:
        starts = torch.arange(env.num_worlds, device=env.device) * last // env.num_worlds
        remaining = last - starts
    else:
        if env.num_worlds != len(library) or env.num_worlds != len(env.motion.lengths):
            raise ValueError("Library evaluation needs one world per clip")
        starts = env.motion.offsets
        remaining = env.motion.lengths - 1
    env.start_frames = starts
    try:
        obs = env.reset()
        live = torch.ones_like(starts, dtype=torch.bool)
        elapsed = torch.zeros_like(starts)
        total = torch.zeros_like(starts, dtype=torch.float32)
        position = torch.zeros_like(total)
        success = torch.zeros_like(live)
        window = round(1 / env.delta_t)
        window_total = torch.zeros_like(total)
        window_success = torch.zeros_like(live)
        for step in range(last):
            obs, reward, term, timeout, info = env.step(policy(obs))
            elapsed += live
            total += torch.where(live, reward * (100 / env.reward_max), 0.0)
            if step < window:
                window_total += torch.where(live, reward * (100 / env.reward_max), 0.0)
                if step + 1 == window:
                    window_success = live & ~env.last_failure
            position += torch.where(live, env.last_errors["position"].sqrt(), 0.0)
            success |= live & (elapsed == remaining) & ~env.last_failure
            live &= ~(term.bool() | timeout.bool())
            if not live.any():
                break
        scores = total / remaining
        eligible = remaining >= window
        fixed = {}
        if eligible.any():
            fixed = dict(
                starts_1s=eligible.sum().item(),
                score_1s=(window_total[eligible] / window).mean().item(),
                completion_1s=window_success[eligible].float().mean().item(),
            )
        if library is not None:
            rows = torch.stack(
                (scores, success, elapsed / remaining, position / elapsed * 100), dim=1
            ).tolist()
            return dict(
                score=scores.mean().item(),
                completion=success.float().mean().item(),
                coverage=(elapsed / remaining).mean().item(),
                relative_body_rms_cm=(position / elapsed).mean().item() * 100,
                clips=[
                    dict(reference=path, score=s, complete=bool(ok), coverage=c, site_rms_cm=e)
                    for path, (s, ok, c, e) in zip(library, rows)
                ],
            )
        return dict(
            **fixed,
            full_score=scores[0].item(),
            full_site_rms_cm=(position[0] / elapsed[0]).item() * 100,
            full_seconds=elapsed[0].item() * env.delta_t,
            full_complete=success[0].item(),
            score=scores.mean().item(),
            completion=success.float().mean().item(),
            coverage=(elapsed / remaining).mean().item(),
            relative_body_rms_cm=(position / elapsed).mean().item() * 100,
        )
    finally:
        env.start_frames = None


class ComparisonPPO(PPOTrainer):
    """Use the existing training loop and count completed iterations in both trainers."""

    def evaluate(self, *, record=False):
        self.report(self.global_step + 1)

    def checkpoint(self):
        return dict(
            algo="ppo",
            actor_state_dict=module_state(self.actor),
            obs_normalizer_state=module_state(self.obs_normalizer),
            args=vars(self.cfg),
        )


def train(env, args):
    folder = args.output / f"{args.algo}_{args.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), output=str(args.output))
    (folder / "settings.json").write_text(json.dumps(config, indent=2))
    if args.algo == "ppo":
        cfg = PPOConfig(
            num_envs=args.envs,
            num_steps_per_env=args.horizon,
            num_learning_iterations=args.updates,
            num_mini_batches=args.minibatches,
            compile=False,
            eval_freq=1,
            record_freq=0,
            save_interval=0,
            logging_interval=25,
        )
        trainer = ComparisonPPO(cfg, env, None, RunPaths(folder.name), env.device)
    else:
        cfg = SAPOConfig.tracking() if args.generalist else SAPOConfig(contact="smooth", integration_retries=4)
        cfg.num_envs = args.envs
        cfg.num_learning_iterations = args.updates
        cfg.horizon = args.horizon
        trainer = SAPOTrainer(cfg, envs=env)

    def report(i):
        if i % args.interval and i != args.updates:
            return
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        checkpoint = trainer.checkpoint()
        checkpoint.update(update=i, training_s=elapsed, experiment=config)
        temp = folder / f"{i}.tmp"
        torch.save(checkpoint, temp)
        temp.replace(folder / f"{i}.pt")
        print(f"checkpoint={i} elapsed={elapsed:.3f}", flush=True)

    torch.cuda.synchronize()
    start = time.perf_counter()
    report(0)
    if args.algo == "ppo":
        trainer.report = report
        trainer.train()
        if not (folder / f"{args.updates}.pt").exists():
            report(args.updates)
    else:
        trainer.train(report=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", choices=["ppo", "sapo"])
    parser.add_argument("--generalist", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference", nargs="+", default=[EnvConfigImitation.reference])
    source.add_argument(
        "--library", type=Path, help="One reference path per line, relative to the working directory"
    )
    parser.add_argument("--output", type=Path, default=Path("models/imitation"))
    parser.add_argument("--envs", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--updates", type=int)
    parser.add_argument("--interval", type=int, default=250)
    parser.add_argument("--minibatches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--evaluate", type=Path, nargs="+")
    args = parser.parse_args()
    refs = args.reference
    if args.library:
        if not args.generalist:
            parser.error("--library requires --generalist")
        try:
            refs = read_library(args.library)
        except ValueError as exc:
            parser.error(str(exc))
        args.library = str(args.library)
    args.reference = refs[0]
    args.references = tuple(refs) if args.generalist else ()
    if len(refs) > 1 and not args.generalist:
        parser.error("Multiple references require --generalist")
    batch_eval = args.evaluate and (args.library or len(refs) > 1)
    if batch_eval:
        if args.envs is not None and args.envs != len(refs):
            parser.error("Library evaluation uses one environment per clip. Omit --envs.")
        args.envs = len(refs)
    if args.algo is None:
        args.algo = "sapo" if args.generalist else "ppo"
    if args.generalist and args.algo != "sapo":
        parser.error("The generalist recipe uses SAPO")
    if args.envs is None:
        args.envs = 4096 if args.generalist else 256
    if args.horizon is None:
        args.horizon = 32 if args.generalist else 16
    if args.updates is None:
        args.updates = 1080 if args.generalist else 1000
    if args.generalist:
        torch.backends.cuda.matmul.allow_tf32 = True
        if not args.evaluate and (args.envs * args.horizon) % 4:
            parser.error("The generalist critic needs four equal minibatches")
    if min(args.envs, args.horizon, args.updates, args.interval, args.minibatches) <= 0:
        parser.error("Counts must be positive")
    if not args.evaluate and args.algo == "ppo" and args.envs * args.horizon % args.minibatches:
        parser.error("The batch must be divisible by the minibatch count")
    wp.set_device("cuda:0")
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        env = make_env(
            EnvConfigImitation(
                reference=args.reference,
                references=args.references,
                generalist=args.generalist,
                default_activation=0.05 if args.generalist else 0.1,
            ),
            args.envs,
            device,
            False,
            False,
        )
        if args.evaluate:
            for path in args.evaluate:
                actor = load_policy(str(path), deterministic=True).to(device)
                result = evaluate(env, actor, library=refs if batch_eval else None)
                print("RESULT", json.dumps(dict(path=str(path), starts=args.envs, **result)), flush=True)
        else:
            train(env, args)


if __name__ == "__main__":
    main()
