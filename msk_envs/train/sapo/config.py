"""SAPO training and network settings."""

from dataclasses import dataclass
from typing import Literal

from msk_envs.train.evaluation import ConfigWithEval


@dataclass
class SAPOConfig(ConfigWithEval):
    num_envs: int = 4096
    num_learning_iterations: int = 1080
    horizon: int = 32
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 0.002
    critic_lr: float = 0.0005
    alpha_lr: float = 0.005
    actor_clip: float = 0.5
    critic_clip: float = 0.5
    critic_epochs: int = 4
    critic_batches: int = 4
    actor_hidden_dims: tuple[int, ...] = (1024, 1024, 512)
    critic_hidden_dims: tuple[int, ...] = (512, 512)
    norm_after_activation: bool = True
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    log_std_mode: Literal["tanh", "clamp"] = "clamp"
    stable_tanh: bool = True
    mean_weight_range: float = 0.001
    muscle_bias: float = -1.5
    motor_bias: float = -1.5
    zero_std_head: bool = False
    initial_alpha: float = 0.1
    entropy_per_action: float = -0.5
    optimizer: Literal["adam", "adamw"] = "adamw"
    decay_updates: int = 1500
    final_lr: float = 1e-5
    ema_rate: float | None = None
    contact: Literal["baseline", "smooth"] = "smooth"
    transition_speed: float = 0.01
    logging_interval: int = 10
    save_interval: int = 250
