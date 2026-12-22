"""Time PPO on synthetic data with CUDA events. Run python -m scripts.benchmark_ppo from the repo root."""
import argparse
import math
import statistics
import tempfile
from types import SimpleNamespace

import torch

from msk_envs.train.common import RunPaths
from msk_envs.train.ppo import PPOConfig, PPOTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--obs", type=int, default=384)
    parser.add_argument("--actions", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=PPOConfig.cuda_graph)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--compile-mode", default=PPOConfig.compile_mode)
    args = parser.parse_args()
    if args.repeats < 1 or not torch.cuda.is_available():
        parser.error("This benchmark needs CUDA and at least one repeat")
    cfg = PPOConfig(bf16=args.bf16, optimizer=args.optimizer, compile_mode=args.compile_mode,
                    cuda_graph=args.cuda_graph, actor_hidden_dims=[1024]*args.layers, critic_hidden_dims=[1024]*args.layers)
    device = torch.device("cuda")
    torch.manual_seed(42)
    env = SimpleNamespace(num_worlds=cfg.num_envs, num_muscles=args.actions,
                          num_obs=lambda: args.obs, num_actions=lambda: args.actions)
    print(torch.cuda.get_device_name(), torch.__version__, args, flush=True)
    with tempfile.TemporaryDirectory() as log_dir:
        paths = RunPaths("benchmark")
        paths.log_dir = log_dir
        trainer = PPOTrainer(cfg, env, None, paths, device)
        trainer.logging_helper.writer.close()
        benchmark(trainer, args.repeats)


def benchmark(trainer, repeats):
    cfg, storage = trainer.cfg, trainer.storage
    storage.observations.normal_()
    storage.rewards.normal_()
    # Timestamp the real trainer without replacing its loss or optimizer implementations.
    events = []

    def stamp():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append(event)

    results = []
    for iteration in range(repeats + 1):
        events.clear()
        stamp()
        with torch.no_grad():
            for i, obs in enumerate(storage.observations):
                actions, log_probs, mu, sigma = trainer.actor.act(obs)
                storage.actions[i].copy_(actions)
                storage.log_probs[i].copy_(log_probs)
                storage.mus[i].copy_(mu)
                storage.sigmas[i].copy_(sigma)
                storage.values[i].copy_(trainer.critic(obs))
            storage.compute_returns(storage.values[-1], cfg.gamma, cfg.lam)
        stamp()
        for data in storage.mini_batch_generator(cfg.num_mini_batches, cfg.num_learning_epochs):
            trainer.training_metrics.add(trainer.update(data))
        stamp()
        events[-1].synchronize()
        metrics = trainer.training_metrics.get_metrics_and_clear()
        if not all(math.isfinite(v) for v in metrics.values()):
            raise RuntimeError(metrics)
        durations = [a.elapsed_time(b) for a, b in zip(events, events[1:])]
        row = durations + [sum(durations)]
        print("warmup" if not iteration else iteration, [round(t, 2) for t in row], flush=True)
        if iteration:
            results.append(row)
    names = ["rollout + GAE", "learning incl. optim", "total"]
    for name, values in zip(names, zip(*results)):
        print(f"{name:>22} {statistics.median(values):9.2f} ms")


if __name__ == "__main__":
    main()
