from dataclasses import dataclass
from typing import Literal

from msk_envs.train.evaluation import ConfigWithEval


@dataclass
class OffPolicyConfig(ConfigWithEval):
    num_envs: int = 4096
    num_learning_iterations: int = 150000
    critic_learning_rate: float = 3e-4
    actor_learning_rate: float = 3e-4

    buffer_size: int = 256 * 25
    """ Replay capacity per environment """
    num_steps: int = 1
    """ Number of steps in the multi-step return """
    gamma: float = 0.99
    tau: float = 0.1
    batch_size: int = 8192
    learning_starts: int = 10
    num_updates: int = 8
    policy_frequency: int = 4
    """ Critic updates per actor update """

    num_atoms: int = 101
    v_min: float = -5.0
    v_max: float = 15.0
    critic_hidden_dim: int = 768
    actor_hidden_dim: int = 512
    num_q_networks: int = 2
    obs_normalization: bool = True
    use_layer_norm: bool = False

    compile: bool = True
    compile_mode: str = "reduce-overhead"
    max_grad_norm: float = 0.0
    amp: bool = True
    amp_dtype: str = "bf16"
    optimizer: Literal["adamw", "muon"] = "adamw"
    weight_decay: float = 0.001

    save_interval: int = 1000
    logging_interval: int = 100
    checkpoint_path: str = ""
