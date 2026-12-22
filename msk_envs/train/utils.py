import os
import pathlib
import random
import re
import statistics
import time
from collections import deque
from contextlib import contextmanager
from typing import Any, Optional, Tuple

import numpy as np
import torch
import wandb
from loguru import logger
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from torch.utils.tensorboard import SummaryWriter

console = Console()


def cpu_state(sd):
    # detach & move to host without locking the compute stream
    return {k: v.detach().to("cpu", non_blocking=True) for k, v in sd.items()}


def init_wandb_run(args):
    if not getattr(args, "use_wandb", False):
        return None

    wandb_resume = None
    wandb_run_id = None

    if getattr(args, "resume", False):
        config = getattr(args, f"{args.algo}_config", None)
        checkpoint_path = getattr(config, "checkpoint_path", "")

        if checkpoint_path:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if "wandb_run_id" in checkpoint:
                wandb_run_id = checkpoint["wandb_run_id"]
                wandb_resume = "must"

        if wandb_resume is None:
            wandb_resume = "allow"

    wandb_kwargs = {
        "project": args.project,
        "name": args.exp_name,
        "save_code": True,
    }
    if wandb_resume:
        wandb_kwargs["resume"] = wandb_resume
    if wandb_run_id:
        wandb_kwargs["id"] = wandb_run_id

    if getattr(args, "resume", False) and getattr(args, "override_wandb_config", False):
        run = wandb.init(**wandb_kwargs)
        run.config.update(vars(args), allow_val_change=True)
        return run

    wandb_kwargs["config"] = vars(args)
    return wandb.init(**wandb_kwargs)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def find_latest_checkpoint(exp_prefix: str, models_dir: str = "models") -> Tuple[
    Optional[str], Optional[str], Optional[int]]:
    """
    Find the latest checkpoint for an experiment prefix.
    
    Searches models/ directory for subdirectories matching {exp_prefix}_* pattern,
    then finds the checkpoint with the highest global_step.
    
    Args:
        exp_prefix: Experiment prefix to search for
        models_dir: Directory containing model checkpoints (default: "models")
    
    Returns:
        Tuple of (checkpoint_path, exp_name, global_step) if found, else (None, None, None)
    """
    if not exp_prefix:
        return None, None, None

    models_path = pathlib.Path(models_dir)
    if not models_path.exists():
        return None, None, None

    latest_checkpoint = None
    latest_exp_name = None
    latest_global_step = -1

    # Pattern to match directories starting with exp_prefix_
    prefix_pattern = re.compile(f"^{re.escape(exp_prefix)}_.*")

    # Search for matching directories
    for exp_dir in models_path.iterdir():
        if not exp_dir.is_dir():
            continue

        dir_name = exp_dir.name
        if not prefix_pattern.match(dir_name):
            continue

        # Search for checkpoint files in this directory
        # Pattern: {exp_name}_{global_step}.pt
        checkpoint_pattern = re.compile(rf"^{re.escape(dir_name)}_(\d+)\.pt$")

        for checkpoint_file in exp_dir.iterdir():
            if not checkpoint_file.is_file() or not checkpoint_file.suffix == ".pt":
                continue

            match = checkpoint_pattern.match(checkpoint_file.name)
            if match:
                global_step = int(match.group(1))
                if global_step > latest_global_step:
                    latest_global_step = global_step
                    latest_checkpoint = str(checkpoint_file)
                    latest_exp_name = dir_name

    if latest_checkpoint is None:
        return None, None, None

    return latest_checkpoint, latest_exp_name, latest_global_step


@torch.no_grad()
def mark_step():
    # call this once per iteration *before* any compiled function
    torch.compiler.cudagraph_mark_step_begin()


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
            num_steps_per_env: int,
            num_learning_iterations: int,
            device: torch.device,
            title: str = "Training Log",
    ):
        """
        num_steps_per_env: number of steps per environment between each call to post_epoch_logging
        num_learning_iterations: total number of learning iterations
        """
        self.writer: SummaryWriter = writer
        self.log_dir: str = str(log_dir)
        self.device: torch.device = device
        self.tot_timesteps: int = 0
        self.tot_time: float = 0.0
        self.collection_time: float = 0.0
        self.learn_time: float = 0.0
        self.num_envs: int = num_envs
        self.num_steps_per_env: int = num_steps_per_env
        self.num_learning_iterations: int = num_learning_iterations
        self.title: str = title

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
            width: int = 80,
            pad: int = 35,
    ) -> None:
        """
        Log [loss_dict] and [extra_log_dicts] ({section_name: {metric_name: value}}) along with episode and timing
        stats, then reset the timers
        """
        samples = len(self._episodes) * self.num_envs
        self._flush_stats()
        self.tot_timesteps += samples
        self.tot_time += self.collection_time + self.learn_time
        iteration_time = self.collection_time + self.learn_time
        fps = int(samples / (self.collection_time + self.learn_time + 1e-8))

        self._logging_to_writer(it=it, loss_dict=loss_dict, extra_log_dicts=extra_log_dicts, fps=fps)
        log_string = self._create_console_output(
            it=it,
            loss_dict=loss_dict,
            extra_log_dicts=extra_log_dicts,
            width=width,
            pad=pad,
            iteration_time=iteration_time,
            fps=fps,
        )
        with Live(Panel(log_string, title=self.title), refresh_per_second=4, console=console):
            pass

        self.learn_time = 0.0
        self.collection_time = 0.0

    def _logging_to_writer(
            self,
            it: int,
            loss_dict: dict[str, float],
            extra_log_dicts: dict[str, dict[str, float]],
            fps: int,
    ) -> None:
        scalars_to_log: dict[str, float] = {f"Loss/{k}": v for k, v in loss_dict.items()}

        # Log extra metrics
        for section_name, section_dict in extra_log_dicts.items():
            for key, value in section_dict.items():
                scalars_to_log[f"{section_name}/{key}"] = value

        # Log performance metrics
        scalars_to_log["Perf/total_fps"] = fps
        scalars_to_log["Perf/collection_time"] = self.collection_time
        scalars_to_log["Perf/learning_time"] = self.learn_time

        # Log reward metrics if available
        if len(self.rewbuffer) > 0:
            scalars_to_log["Train/mean_reward"] = statistics.mean(self.rewbuffer)
            scalars_to_log["Train/mean_reward/time"] = statistics.mean(self.rewbuffer)
        if len(self.lenbuffer) > 0:
            scalars_to_log["Train/mean_episode_length"] = statistics.mean(self.lenbuffer)
            scalars_to_log["Train/mean_episode_length/time"] = statistics.mean(self.lenbuffer)

        scalars_to_log["Train/num_samples"] = self.tot_timesteps

        for k, v in scalars_to_log.items():
            self.writer.add_scalar(k, v, global_step=it)
        if wandb.run is not None:
            wandb.log(dict(scalars_to_log, global_step=it), step=it)

    def _create_console_output(
            self,
            it: int,
            loss_dict: dict[str, float],
            extra_log_dicts: dict[str, dict[str, float]],
            width: int,
            pad: int,
            iteration_time: float,
            fps: int,
    ) -> str:
        header = f" \033[1m Learning iteration {it}/{self.num_learning_iterations} \033[0m "

        # Base log string with computation info
        log_string = (
            f"""{header.center(width, " ")}\n\n"""
            f"""{"Computation:":>{pad}} {fps:.0f} steps/s """
            f"""(Collection: {self.collection_time:.3f}s, Learning {self.learn_time:.3f}s)\n"""
        )

        # Add training metrics if available
        if len(self.rewbuffer) > 0:
            log_string += f"""{"Mean reward:":>{pad}} {statistics.mean(self.rewbuffer):.2f}\n"""
        if len(self.lenbuffer) > 0:
            log_string += f"""{"Mean episode length:":>{pad}} {statistics.mean(self.lenbuffer):.2f}\n"""

        # Add loss metrics
        for key, value in loss_dict.items():
            log_string += f"{f'{key}:':>{pad}} {value:.4f}\n"

        # Add extra metrics
        for section_name, section_dict in extra_log_dicts.items():
            for key, value in section_dict.items():
                log_string += f"{f'{section_name}/{key}:':>{pad}} {value:.4f}\n"

        eta = self.tot_time / (it + 1) * (self.num_learning_iterations - it)

        # Add timing info
        log_string += (
            f"""{"-" * width}\n"""
            f"""{"Total timesteps:":>{pad}} {self.tot_timesteps}\n"""
            f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
            f"""{"Total time:":>{pad}} {self.tot_time:.2f}s\n"""
            f"""{"ETA:":>{pad}} {eta:.1f}s\n"""
        )
        log_string += f"Logging Directory: {self.log_dir}"

        return log_string

    def save_checkpoint_artifact(self, state_dict: dict[str, Any], path: str) -> None:
        if not path.startswith(self.log_dir):
            raise ValueError(f"Path {path} is not in the logging directory {self.log_dir}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        logger.info(f"Saving checkpoint to {path}")
        torch.save(state_dict, path)
        self.save_to_wandb(path)

    def save_to_wandb(self, file_path: str) -> None:
        """Saves file to wandb if run is initialized."""
        if wandb.run is None:
            return
        wandb.save(file_path, base_path=self.log_dir)
