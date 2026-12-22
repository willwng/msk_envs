"""PPO evaluation without allocating or serializing recorded frames."""
import math
import random
from contextlib import contextmanager

import numpy as np
import torch


@contextmanager
def evaluation_rng(device: torch.device, seed: int):
    """Repeat evaluation starts without advancing the training generators."""
    py_state, np_state = random.getstate(), np.random.get_state()
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


@torch.no_grad()
def score_policy(env, policy):
    """Score the first episode of each row, including the terminal transition before auto-reset."""
    obs = env.reset()
    active = torch.ones(env.num_worlds, dtype=torch.bool, device=obs.device)
    returns = torch.zeros_like(active, dtype=torch.float32)
    lengths = torch.zeros_like(active, dtype=torch.long)
    velocity = None
    limit = math.ceil(env.max_episode_duration / env.delta_t)
    for _ in range(limit):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        returns.add_(torch.where(active, reward, 0.0))
        lengths.add_(active)
        speed = info["raw_rewards"].get("rew_vel")
        if speed is not None:
            if velocity is None:
                velocity = torch.zeros_like(returns)
            velocity.add_(torch.where(active, speed, 0.0))
        active &= ~(terminated.bool() | truncated.bool())
        if not active.any():
            break
    metrics = {"return": returns.mean(), "length": lengths.float().mean(),
               "full_length": (lengths == limit).float().mean()}
    if velocity is not None:
        metrics["velocity"] = (velocity / lengths).mean()
    return dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
