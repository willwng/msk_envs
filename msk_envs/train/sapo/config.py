"""SAPO training and network settings."""

from dataclasses import dataclass
from typing import Literal


@dataclass
class SAPOConfig:
    num_envs: int = 32
    num_learning_iterations: int = 35
    horizon: int = 3
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 3e-4
    critic_lr: float = 1e-3
    alpha_lr: float = 0.005
    actor_clip: float = 1.0
    critic_clip: float = 1.0
    critic_epochs: int = 4
    critic_batches: int = 1
    actor_hidden_dims: tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: tuple[int, ...] = (512, 512)
    norm_after_activation: bool = False
    log_std_min: float = -5.0
    log_std_max: float = 1.0
    log_std_mode: Literal["tanh", "clamp"] = "tanh"
    stable_tanh: bool = False
    mean_weight_range: float = 0.0
    muscle_bias: float = -0.6
    motor_bias: float = 0.0
    zero_std_head: bool = True
    initial_alpha: float = 1.0
    entropy_per_action: float = -3.0
    optimizer: Literal["adam", "adamw"] = "adam"
    decay_updates: int = 0
    final_lr: float = 1e-5
    ema_rate: float | None = 0.1
    model: str = "sprinter"
    contact: Literal["baseline", "smooth", "detach"] = "baseline"
    transition_speed: float = 0.01
    critic_mode: Literal["full", "kinematics", "detach-muscles", "velocity-only"] = "full"
    init_ppo: str | None = None
    init_ppo_critic: bool = False
    logging_interval: int = 10
    save_interval: int = 250
    integration_retries: int = 0

    @classmethod
    def tracking(cls):
        """Multi-motion tracking preset. All fields remain independently configurable."""
        return cls(
            num_envs=4096,
            horizon=32,
            num_learning_iterations=1080,
            lr=0.002,
            critic_lr=0.0005,
            actor_hidden_dims=(1024, 1024, 512),
            norm_after_activation=True,
            log_std_max=2.0,
            log_std_mode="clamp",
            stable_tanh=True,
            mean_weight_range=0.001,
            muscle_bias=-1.5,
            motor_bias=-1.5,
            zero_std_head=False,
            initial_alpha=0.1,
            entropy_per_action=-0.5,
            optimizer="adamw",
            ema_rate=None,
            actor_clip=0.5,
            critic_clip=0.5,
            critic_batches=4,
            decay_updates=1500,
            contact="smooth",
            integration_retries=4,
        )

    @classmethod
    def from_options(cls, args):
        """Extract SAPO options from the standalone sprint experiments."""
        from dataclasses import fields

        options = {f.name: getattr(args, f.name) for f in fields(cls) if hasattr(args, f.name)}
        if options.get("init_ppo"):
            options["init_ppo"] = str(options["init_ppo"])
        return cls(**options)

    def validate(self):
        if (
            min(
                self.num_envs,
                self.num_learning_iterations,
                self.horizon,
                self.critic_batches,
                self.critic_epochs,
                self.logging_interval,
                self.save_interval,
            )
            <= 0
        ):
            raise ValueError("SAPO counts must be positive")
        if self.num_envs * self.horizon % self.critic_batches:
            raise ValueError("The rollout must divide evenly into critic batches")
        if not 0 <= self.gamma <= 1 or not 0 <= self.lam <= 1:
            raise ValueError("Discount and trace decay must be in [0, 1]")
        if self.init_ppo_critic and not self.init_ppo:
            raise ValueError("PPO critic initialization requires a PPO checkpoint")
        if (
            not self.actor_hidden_dims
            or not self.critic_hidden_dims
            or min(*self.actor_hidden_dims, *self.critic_hidden_dims) <= 0
        ):
            raise ValueError("Hidden widths must be positive")
        if self.log_std_min >= self.log_std_max or self.mean_weight_range < 0:
            raise ValueError("Invalid standard deviation bounds or mean initialization range")
        if self.ema_rate is not None and not 0 < self.ema_rate <= 1:
            raise ValueError("EMA rate must be in (0, 1]")
        if (
            min(self.actor_clip, self.critic_clip, self.lr, self.critic_lr, self.alpha_lr) <= 0
            or self.decay_updates < 0
        ):
            raise ValueError("Invalid SAPO learning rate, decay schedule or gradient limit")
        if (
            self.initial_alpha <= 0
            or self.entropy_per_action >= 0
            or self.integration_retries < 0
            or self.transition_speed <= 0
        ):
            raise ValueError("Invalid SAPO temperature, entropy, retry count or friction speed")
