from dataclasses import dataclass

from msk_envs.train.off_policy import OffPolicyConfig


@dataclass
class TD3Config(OffPolicyConfig):
    critic_learning_rate_end: float = 3e-5
    actor_learning_rate_end: float = 3e-5
    policy_noise: float = 0.001
    noise_clip: float = 0.5
    use_cdq: bool = True

    std_min: float = 0.001
    std_max: float = 0.4

    compile_backend: str = "inductor"
    reward_normalization: bool = False
    save_optimizer_state: bool = False

    async_training: bool = False
    """ Overlap simulation with updates from the previous replay buffer """
