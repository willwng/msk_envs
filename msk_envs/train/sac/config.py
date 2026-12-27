from dataclasses import dataclass

from msk_envs.train.off_policy import OffPolicyConfig


@dataclass
class SACConfig(OffPolicyConfig):
    alpha_learning_rate: float = 3e-4
    target_entropy_ratio: float = 0.1
    alpha_init: float = 0.001
    use_autotune: bool = True
    use_tanh: bool = True
    log_std_max: float = 0.0
    log_std_min: float = -5.0

    @property
    def actor_hidden_dims(self) -> tuple[int, ...]:
        width = self.actor_hidden_dim
        return width, width // 2, width // 4
