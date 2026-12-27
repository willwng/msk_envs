""" Common training algorithms utils """
import random

import numpy as np
import torch
import torch.nn as nn

torch.set_float32_matmul_precision("high")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


@torch.no_grad()
def mark_step():
    """ call this once per iteration *before* any compiled function """
    torch.compiler.cudagraph_mark_step_begin()


def clip_grad_norm(parameters, max_grad_norm: float, device: torch.device) -> torch.Tensor:
    """ Clip gradients to [max_grad_norm] (if > 0) and return their norm (0 if not clipped) """
    if max_grad_norm > 0:
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm=max_grad_norm)
    return torch.tensor(0.0, device=device)


@torch.no_grad()
def soft_update(source: nn.Module, target: nn.Module, tau: float) -> None:
    """ target <- (1 - tau) * target + tau * source """
    src_ps = [p.data for p in source.parameters()]
    tgt_ps = [p.data for p in target.parameters()]
    torch._foreach_mul_(tgt_ps, 1.0 - tau)
    torch._foreach_add_(tgt_ps, src_ps, alpha=tau)


def raw_reward_means(info: dict) -> dict:
    """ Mean of each reward term before its lambda multiplier, for logging """
    return {f"{name}_raw": value.mean() for name, value in info["raw_rewards"].items()}


def print_config(cfg, title: str) -> None:
    print(f"{title}:")
    for field in cfg.__dataclass_fields__:
        print(f"  {field}: {getattr(cfg, field)}")
