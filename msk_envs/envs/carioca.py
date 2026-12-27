import torch

from msk_envs.geometry import FWD_IDX, SIDE_IDX, build_axis
from .lanes import LanesEnv


class CariocaEnv(LanesEnv):
    """ Move sideways, alternating right-foot crossings in front and behind with a neutral step between. """
    target_dir = build_axis(SIDE_IDX, 1.0)
    angle_tolerance = 45.0
    lane_width = 1.0
    cross_threshold = 0.05
    forward_threshold = 0.1
    max_phase_duration = 0.67

    NEUTRAL_1, CROSS_FRONT, NEUTRAL_2, CROSS_BEHIND = range(4)
    NUM_PHASES = 4

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.phase = torch.zeros(self.num_worlds, dtype=torch.long, device=self.device)
        self.cross_timer = torch.zeros_like(self.phase)
        self.max_phase_steps = max(1, round(self.max_phase_duration / self.delta_t))
        self.right_foot_collider_ids = [i for name, i in self.collider_id_lookup.items() if "right_foot" in name]

    def _upon_reset_pre_sim(self, reset_mask: torch.Tensor) -> None:
        self.phase[reset_mask] = 0
        self.cross_timer[reset_mask] = 0

    def observe(self, q, v, activations, fiber_lengths, motors) -> torch.Tensor:
        phase = torch.zeros(self.num_worlds, self.NUM_PHASES, device=self.device)
        phase.scatter_(1, self.phase[:, None], 1.0)
        return super().observe(q, v, activations, fiber_lengths, motors, suffix=(phase, self.cross_timer.float()[:, None]))

    def _compute_raw_reward_dict(self):
        super()._compute_raw_reward_dict()
        self.reward_dict["rew_alive"] = torch.ones(self.num_worlds, device=self.device)

    def _update_carioca_state(self) -> torch.Tensor:
        """ Advance completed phases and flag crossings in the wrong direction. """
        left, right = self.toes_ids
        delta = self.body_positions[:, right] - self.body_positions[:, left]
        touchdown = (self.collider_forces[:, self.right_foot_collider_ids].abs() > 0).any(dim=1)
        crossed = touchdown & (self.grf.norm(dim=1) > 0) & (delta[:, FWD_IDX] > self.forward_threshold)
        front = crossed & (delta[:, SIDE_IDX] > self.cross_threshold)
        behind = crossed & (delta[:, SIDE_IDX] < -self.cross_threshold)
        neutral = delta[:, FWD_IDX] < -self.forward_threshold

        conditions = torch.stack((front, neutral, behind, neutral), dim=1)
        completed = conditions.gather(1, self.phase[:, None]).squeeze(1)
        wrong_cross = ((self.phase == self.NEUTRAL_1) & behind) | ((self.phase == self.NEUTRAL_2) & front)
        self.phase = torch.where(completed, (self.phase + 1) % self.NUM_PHASES, self.phase)
        self.cross_timer = torch.where(completed, 0, self.cross_timer + 1)
        return wrong_cross

    def _get_terminated(self) -> torch.Tensor:
        stuck = self.cross_timer >= self.max_phase_steps
        wrong_cross = self._update_carioca_state()
        return (self._get_lane_terminated() | stuck | wrong_cross).float()
