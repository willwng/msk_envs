import torch

from msk_envs.geometry import UP_IDX
from msk_envs.envs.utils.rewards import joint_penalty, has_fallen, velocity_reward, tolerance
from .base import MSKEnv


class VerticalEnv(MSKEnv):
    """ Jump to reach the right hand to rim height within the first second """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hand_r_id = self.body_id_lookup["hand_r"]

        self.jump_height = 3.05  # NBA rim height
        self.max_velocity = 5.0
        self.max_height_reached = 0.0

    def _compute_raw_reward_dict(self):
        # Based on humenv
        hand_height = self.body_positions[:, self.hand_r_id, UP_IDX]
        root_velocity = velocity_reward(self.body_velocities, self.root_id, UP_IDX, linear=True)

        jumping = tolerance(
            hand_height,
            bounds=(self.jump_height, self.jump_height + 0.1),
            margin=self.jump_height,
            value_at_margin=0.01,
        )
        up_velocity = tolerance(
            root_velocity,
            bounds=(self.max_velocity, torch.inf),
            margin=self.max_velocity,
            value_at_margin=0.0,
        )

        self.reward_dict = {
            "rew_jump": (jumping * up_velocity).masked_fill(self.time > 1.0, 0.0),
            "rew_limit": joint_penalty(self.ufrc_limit),
            "rew_alive": torch.ones_like(jumping),
        }

    def observe(self, q, v, activations, fiber_lengths, motors) -> torch.Tensor:
        return super().observe(q, v, activations, fiber_lengths, motors, prefix=(self.time.float()[:, None],))

    def _get_terminated(self):
        return has_fallen(self.root_pos, self.ground_rotation, min_root=0.3).float()

    def update_metrics(self) -> None:
        max_hand_height = self.body_positions[:, self.hand_r_id, UP_IDX].max()
        self.max_height_reached = max(max_hand_height, self.max_height_reached)

    def additional_metrics(self) -> dict:
        return {
            "max_height_reached": self.max_height_reached,
        }
