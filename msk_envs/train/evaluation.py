import math
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from loguru import logger

from msk_envs.record.logged_sim import EpisodeStats, LoggedSim
from msk_envs.train.run_paths import RunPaths

if TYPE_CHECKING:
    from msk_envs.envs.base import MSKEnv


@dataclass(kw_only=True)
class ConfigWithEval:
    num_eval_envs: int = 1
    eval_freq: int = 100
    """eval_freq=0 disables scoring"""
    eval_seed: int = 997
    """Fixed evaluation seed"""

    record_freq: int = 250
    """record_freq=0 disables recording"""
    record_analytics: bool = False
    """Also export frame data and analytics PDFs on recording iterations"""
    record_fps: float = 100.0
    """FPS for recordings (independent of the policy control rate)"""


@contextmanager
def evaluation_rng(device: torch.device, seed: int):
    """ Repeat evaluation starts without advancing the training generators """
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


@torch.no_grad()
def score_policy(env, policy):
    """ Score one episode per world """
    obs = env.reset()
    stats = EpisodeStats(env.num_worlds, obs.device)
    max_steps = math.ceil(env.max_episode_duration / env.delta_t)
    for _ in range(max_steps):
        obs, reward, terminated, truncated, _ = env.step(policy(obs))
        stats.update(reward, terminated, truncated)
        if stats.finished.all():
            break

    mean_return, mean_length = stats.means()
    return {"return": mean_return, "length": mean_length}


@torch.no_grad()
@torch.compiler.disable
def record_policy(
        eval_envs: "MSKEnv",
        policy: Callable[[torch.Tensor], torch.Tensor],
        paths: RunPaths,
        global_step: int,
        device: torch.device,
        *,
        delta_t_log: float = 0.01,
        analytics: bool = False,
) -> tuple[float, float]:
    """ Record one episode, return its mean return and length. Optionally save frame data and analytics """
    sim = LoggedSim(eval_envs, device=device, delta_t_log=delta_t_log, analytics=analytics)
    sim.rollout(policy)
    sim.save_animation(paths.trajectories, str(global_step), use_gzip=True)
    if analytics:
        sim.save_frame_data(paths.frames, str(global_step), use_gzip=True)
        sim.save_analytics(paths.analytics, str(global_step))

    eval_avg_return, eval_avg_length = sim.stats.means()
    logger.info(f"Eval Average Return: {eval_avg_return}, Eval Average Length: {eval_avg_length}")
    return eval_avg_return, eval_avg_length


@contextmanager
def _evaluation_timer(name: str, step: int, writer):
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        if writer is not None:
            writer.add_scalar(f"Eval/{name}_seconds", elapsed, step)
        logger.info(f"{name} step {step} took {elapsed:.3f}s")


def evaluate_policy(env, policy, cfg: ConfigWithEval, paths, step, device, writer, *, record: bool):
    """ Evaluate (optionally record) policy """
    with _evaluation_timer("record" if record else "score", step, writer):
        if record:
            return record_policy(
                env, policy, paths, step, device, delta_t_log=1.0 / cfg.record_fps, analytics=cfg.record_analytics
            )
        metrics = score_policy(env, policy)

    if writer is not None:
        for name, value in metrics.items():
            writer.add_scalar(f"Eval/{name}", value, step)
    logger.info(f"Evaluation step {step}: {metrics}")
    return metrics["return"], metrics["length"]
