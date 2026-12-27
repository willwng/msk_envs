import math

import torch

from msk_envs.geometry import FWD_IDX, SIDE_IDX
from msk_envs.envs.utils.rewards import joint_penalty, has_fallen, muscle_passive_penalty
from .base import MSKEnv


class LocomotionEnv(MSKEnv):
    """ General locomotion: track a per-episode commanded horizontal velocity. """

    # Command sampling settings
    speed_min: float = 0.0
    speed_max: float = 4.0
    heading_range_deg: float = 120.0
    """ Half-cone about +forward that commanded headings are sampled from """
    stand_prob: float = 0.1
    """ Fraction of commands that are "stand still" (zero velocity), for robustness """
    track_sigma: float = 0.25

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.heading_range = math.radians(self.heading_range_deg)

        self.command_vel = torch.zeros((self.num_worlds, 2), device=self.device)
        self.obs_qpos_ids = self._qpos_ids_excluding("pelvis_tx", "pelvis_tz")
        self.velocity_error = torch.zeros_like(self.command_vel)

    def _sample_commands(self, reset_mask: torch.Tensor) -> None:
        """ Sample a new velocity command for the envs flagged in reset_mask. """
        n = int(reset_mask.sum())
        if n == 0:
            return
        speed = torch.rand(n, device=self.device) * (self.speed_max - self.speed_min) + self.speed_min
        angle = (torch.rand(n, device=self.device) * 2.0 - 1.0) * self.heading_range
        stand = torch.rand(n, device=self.device) < self.stand_prob
        speed = torch.where(stand, torch.zeros_like(speed), speed)
        cmd = torch.stack([speed * torch.cos(angle), speed * torch.sin(angle)], dim=1)  # (FWD, SIDE)
        self.command_vel[reset_mask] = cmd

    def _upon_reset_post_sim(self, reset_mask: torch.Tensor) -> None:
        self._sample_commands(reset_mask)

    def observe(self, q, v, activations, fiber_lengths, motors) -> torch.Tensor:
        return super().observe(q, v, activations, fiber_lengths, motors, prefix=(self.command_vel,))

    def _compute_raw_reward_dict(self):
        velocity = self.body_lin_velocities[:, self.root_id][:, [FWD_IDX, SIDE_IDX]]
        self.velocity_error = velocity - self.command_vel
        self.reward_dict = {
            "rew_vel_track": torch.exp(-self.track_sigma * self.velocity_error.square().sum(dim=1)),
            "rew_alive": torch.ones(self.num_worlds, device=self.device),
            "rew_limit": joint_penalty(self.ufrc_limit),
            "rew_muscle_passive": muscle_passive_penalty(self.muscle_passive_length_multiplier, threshold=0.1),
        }

    def _get_terminated(self):
        return has_fallen(self.root_pos, self.ground_rotation).float()

    def additional_metrics(self) -> dict:
        return {
            "vel_track_err": self.velocity_error.norm(dim=1).mean().item(),
            "command_speed_mean": self.command_vel.norm(dim=1).mean().item(),
        }
