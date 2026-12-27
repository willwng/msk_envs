import os
from pathlib import Path

import torch
import torch.nn as nn
import wandb

from .logging import LoggingHelper


def cpu_state(sd):
    return {k: v.detach().cpu() for k, v in sd.items()}


def module_state(module: nn.Module) -> dict:
    return cpu_state(module.state_dict())


def save_checkpoint(path: str | Path, global_step: int, cfg, state: dict, logging_helper: LoggingHelper = None) -> None:
    """
    Save [state] along with the step and training config. The config is stored as a dict under "args", which
    inference loaders use to rebuild the networks. With [logging_helper], the checkpoint is also uploaded to wandb.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    args = {**vars(cfg), **state.get("args", {})}
    checkpoint = {**state, "args": args, "global_step": global_step}
    if wandb.run is not None:
        checkpoint["wandb_run_id"] = wandb.run.id
    if logging_helper is not None:
        logging_helper.save_checkpoint_artifact(checkpoint, path)
    else:
        torch.save(checkpoint, path)
    print(f"Saved checkpoint to {path}")
