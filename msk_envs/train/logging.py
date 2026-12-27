import os
import pathlib
import statistics
import time
from collections import deque
from contextlib import contextmanager
from typing import Any

import torch
import wandb
from loguru import logger
from torch.utils.tensorboard import SummaryWriter

from .run_paths import RunPaths


def init_wandb_run(args):
    if args.disable_wandb:
        return

    kwargs = dict(project=args.project, name=args.exp_name, save_code=True)
    if args.resume:
        kwargs["resume"] = "allow"
        checkpoint_path = getattr(args, f"{args.algo}_config").checkpoint_path
        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if checkpoint.get("wandb_run_id"):
                kwargs.update(id=checkpoint["wandb_run_id"], resume="must")

        if args.override_wandb_config:
            run = wandb.init(**kwargs)
            run.config.update(vars(args), allow_val_change=True)
            return run

    return wandb.init(config=vars(args), **kwargs)


class TensorAverageMeterDict:
    """Keep detached metric sums on device until logging, including across CUDA graph replays."""

    def __init__(self):
        self.sums = {}
        self.counts = {}

    @torch.no_grad()
    def add(self, data_dict):
        for key, value in data_dict.items():
            if isinstance(value, torch.Tensor):
                value = value.detach().float()
                value = value.reshape(()) if value.numel() == 1 else value.mean()
            if key in self.sums:
                self.sums[key] += value
            else:
                self.sums[key] = value.clone() if isinstance(value, torch.Tensor) else float(value)
            self.counts[key] = self.counts.get(key, 0) + 1

    def get_metrics_and_clear(self):
        metrics = {}
        tensors = {}
        for key, value in self.sums.items():
            if isinstance(value, torch.Tensor):
                tensors.setdefault(value.device, {})[key] = value
            else:
                metrics[key] = value / self.counts[key]
        for group in tensors.values():
            totals = torch.stack(list(group.values())).tolist()
            metrics.update({k: v / self.counts[k] for k, v in zip(group, totals)})
        self.sums.clear()
        self.counts.clear()
        return metrics


class LoggingHelper:
    """ Tracks episode returns/lengths and timing, and logs metrics to TensorBoard, wandb and the console """

    def __init__(
            self,
            writer: SummaryWriter,
            log_dir: str | pathlib.Path,
            num_envs: int,
            num_learning_iterations: int,
            device: torch.device,
    ):
        self.writer: SummaryWriter = writer
        self.log_dir: str = str(log_dir)
        self.device: torch.device = device
        self.tot_timesteps: int = 0
        self.tot_time: float = 0.0
        self.collection_time: float = 0.0
        self.learn_time: float = 0.0
        self.num_envs: int = num_envs
        self.num_learning_iterations: int = num_learning_iterations

        # Episode returns and lengths, over the last 100 finished episodes
        self.rewbuffer: deque[float] = deque(maxlen=100)
        self.lenbuffer: deque[float] = deque(maxlen=100)
        self.cur_reward_sum: torch.Tensor = torch.zeros(num_envs, dtype=torch.float, device=self.device)
        self.cur_episode_length: torch.Tensor = torch.zeros(num_envs, dtype=torch.float, device=self.device)

        self._episodes = []
        self._timings = []

    @contextmanager
    def _record_time(self, name):
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            yield
            end.record(stream)
            self._timings.append((name, start, end))
        else:
            start = time.perf_counter()
            yield
            setattr(self, name, getattr(self, name) + time.perf_counter() - start)

    def record_collection_time(self):
        return self._record_time("collection_time")

    def record_learn_time(self):
        return self._record_time("learn_time")

    @torch.no_grad()
    def update_episode_stats(self, rewards: torch.Tensor, dones: torch.Tensor) -> None:
        self.cur_reward_sum.add_(rewards)
        self.cur_episode_length.add_(1)
        # Snapshot before resetting. Zero length marks unfinished worlds.
        completed = torch.stack((self.cur_reward_sum, self.cur_episode_length), dim=1)
        completed[:, 1].masked_fill_(~dones, 0)
        self._episodes.append(completed)
        self.cur_reward_sum.masked_fill_(dones, 0)
        self.cur_episode_length.masked_fill_(dones, 0)

    def _flush_stats(self):
        if self._episodes:
            episodes = torch.cat(self._episodes)
            recent = episodes[episodes[:, 1] > 0][-self.rewbuffer.maxlen:].cpu()
            self.rewbuffer.extend(recent[:, 0].tolist())
            self.lenbuffer.extend(recent[:, 1].tolist())
            self._episodes.clear()
        if self._timings:
            self._timings[-1][2].synchronize()
            for name, start, end in self._timings:
                setattr(self, name, getattr(self, name) + start.elapsed_time(end) / 1000)
            self._timings.clear()

    def post_epoch_logging(
            self,
            it: int,
            loss_dict: dict[str, float],
            extra_log_dicts: dict[str, dict[str, float]],
    ) -> None:
        samples = len(self._episodes) * self.num_envs
        self._flush_stats()
        elapsed = self.collection_time + self.learn_time
        self.tot_timesteps += samples
        self.tot_time += elapsed
        fps = int(samples / (elapsed + 1e-8))

        extra = {f"{section}/{key}": value for section, terms in extra_log_dicts.items()
                 for key, value in terms.items()}
        scalars = {f"Loss/{key}": value for key, value in loss_dict.items()}
        scalars.update(extra)
        scalars["Perf/total_fps"] = fps
        scalars["Perf/collection_time"] = self.collection_time
        scalars["Perf/learning_time"] = self.learn_time
        scalars["Train/num_samples"] = self.tot_timesteps

        lines = [
            f"Learning iteration {it}/{self.num_learning_iterations}",
            f"{fps} steps/s  Collection {self.collection_time:.3f}s  Learning {self.learn_time:.3f}s",
        ]
        for name, history in (("mean_reward", self.rewbuffer), ("mean_episode_length", self.lenbuffer)):
            if history:
                mean = statistics.mean(history)
                scalars[f"Train/{name}"] = mean
                scalars[f"Train/{name}/time"] = mean
                lines.append(f"{name:>35}  {mean:.2f}")

        for key, value in scalars.items():
            self.writer.add_scalar(key, value, global_step=it)
        if wandb.run is not None:
            wandb.log(dict(scalars, global_step=it), step=it)

        lines.extend(f"{key:>35}  {value:.4f}" for key, value in {**loss_dict, **extra}.items())
        eta = self.tot_time / (it + 1) * (self.num_learning_iterations - it)
        lines.append(f"{self.tot_timesteps} steps  Iteration {elapsed:.2f}s  Total {self.tot_time:.2f}s  ETA {eta:.1f}s")
        lines.append(self.log_dir)
        print("\n".join(lines), flush=True)
        self.learn_time = 0.0
        self.collection_time = 0.0

    def save_checkpoint_artifact(self, state_dict: dict[str, Any], path: str | pathlib.Path) -> None:
        if not pathlib.Path(path).resolve().is_relative_to(pathlib.Path(self.log_dir).resolve()):
            raise ValueError(f"Path {path} is not in the logging directory {self.log_dir}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        logger.info(f"Saving checkpoint to {path}")
        torch.save(state_dict, path)
        self.save_to_wandb(str(path))

    def save_to_wandb(self, file_path: str) -> None:
        """Saves file to wandb if run is initialized."""
        if wandb.run is None:
            return
        wandb.save(file_path, base_path=self.log_dir)


def make_logging_helper(paths: RunPaths, device: torch.device, num_envs: int,
                        num_learning_iterations: int) -> LoggingHelper:
    writer = SummaryWriter(log_dir=paths.log_dir, flush_secs=10)
    return LoggingHelper(
        writer,
        log_dir=paths.log_dir,
        device=device,
        num_envs=num_envs,
        num_learning_iterations=num_learning_iterations,
    )
