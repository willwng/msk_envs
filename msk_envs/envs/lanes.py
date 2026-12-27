import torch

from msk_envs.geometry import FWD_IDX, SIDE_IDX, UP_IDX, build_axis
from msk_envs.envs.utils.rewards import (
    facing_direction, has_fallen, joint_penalty, mid_lane_reward, muscle_passive_penalty, velocity_reward,
)
from msk_envs.envs.utils.scene_settings import SceneSettings
from .base import MSKEnv


class LanesEnv(MSKEnv):
    """ The agent must move forward (+x) while facing [target_dir] and staying within its lane """

    target_dir: list[float]
    """ Horizontal direction the pelvis must face """
    angle_tolerance: float = 30.0
    """ Terminate when the pelvis faces more than this many degrees away from target_dir """
    lane_width: float = 0.6
    """ Terminate when either toe is further than this from the lane center """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.target_dir[UP_IDX] == 0.0, "Target direction should be horizontal only"

        # Precompute 2d target facing direction
        self.target_facing = torch.tensor(self.target_dir, device=self.device).unsqueeze(0)
        self.target_facing = self.target_facing[:, [FWD_IDX, SIDE_IDX]]
        self.target_facing = self.target_facing / torch.norm(self.target_facing, dim=1, keepdim=True)

        self.fwd_axis = torch.tensor(build_axis(FWD_IDX, 1.0), device=self.device).unsqueeze(0)
        self.toes_ids = [self.body_id_lookup["toes_l"], self.body_id_lookup["toes_r"]]
        self.cos_angle_threshold = torch.cos(torch.deg2rad(torch.tensor(self.angle_tolerance, device=self.device)))
        self.obs_qpos_ids = self._qpos_ids_excluding("pelvis_tx")
        self.max_distance_reached = 0.0

    def lane_rewards(self, velocities, root_pos, limit_torques) -> dict:
        return {
            "rew_vel": velocity_reward(velocities, self.root_id, FWD_IDX, linear=True),
            "rew_mid_lane": mid_lane_reward(root_pos[:, SIDE_IDX]),
            "rew_limit": joint_penalty(limit_torques),
        }

    def _compute_raw_reward_dict(self):
        self.reward_dict = self.lane_rewards(self.body_velocities, self.root_pos, self.ufrc_limit)
        self.reward_dict.update(
            rew_spring=joint_penalty(self.ufrc_spring),
            rew_damper=joint_penalty(self.ufrc_damper),
            rew_muscle_passive=muscle_passive_penalty(self.muscle_passive_length_multiplier, threshold=0.1),
        )

    def _get_lane_terminated(self) -> torch.Tensor:
        return self.lane_terminated(self.body_positions, self.body_rotations)

    def lane_terminated(self, positions, rotations) -> torch.Tensor:
        """ Fallen, a toe out of the lane, or the pelvis not facing the target direction """
        fallen = has_fallen(root_pos=positions[:, self.root_id], ground_rotation=self.ground_rotation)

        left, right = self.toes_ids
        toes_out = ((positions[:, left, SIDE_IDX].abs() > self.lane_width) |
                    (positions[:, right, SIDE_IDX].abs() > self.lane_width))
        facing = facing_direction(rotations[:, self.root_id], self.fwd_axis, self.target_facing, self.cos_angle_threshold)
        return fallen | toes_out | ~facing

    def _get_terminated(self):
        return self._get_lane_terminated().float()

    def scene_settings(self, world_id: int = 0) -> SceneSettings:
        if self.ground_rotation[3] != 1:
            return SceneSettings()
        return SceneSettings(lanes=True, lane_width=self.lane_width, meter_markers=True)

    def update_metrics(self) -> None:
        max_forward = self.root_pos[:, FWD_IDX].max()
        self.max_distance_reached = max(max_forward, self.max_distance_reached)

    def additional_metrics(self) -> dict:
        return {
            "max_distance_reached": self.max_distance_reached,
        }


class SprintingEnv(LanesEnv):
    target_dir = build_axis(FWD_IDX, 1.0)


class BackPedalEnv(LanesEnv):
    """ Run forward while facing backwards """
    target_dir = build_axis(FWD_IDX, -1.0)
    angle_tolerance = 15.0


class SideShuffleEnv(LanesEnv):
    """ Face sideways and move forward without crossing legs """
    target_dir = build_axis(SIDE_IDX, 1.0)

    def _get_terminated(self):
        # The right toe went past the left toe
        left_toe_x = self.body_positions[:, self.toes_ids[0], FWD_IDX]
        right_toe_x = self.body_positions[:, self.toes_ids[1], FWD_IDX]
        right_toe_crossed = right_toe_x > left_toe_x

        return (self._get_lane_terminated() | right_toe_crossed).float()


class HopEnv(LanesEnv):
    """ Hop forward on the right leg, keeping the left foot off the ground and the left knee bent """
    target_dir = build_axis(FWD_IDX, 1.0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.left_knee_qpos_idx = self.qpos_id_lookup["knee_angle_l"]
        self.left_knee_min_angle = -torch.deg2rad(torch.tensor(50.0, device=self.device))

    def _get_terminated(self):
        # Left toe is too low
        left_toe_height = self.body_positions[:, self.toes_ids[0], UP_IDX]
        left_toe_on_ground = left_toe_height < 0.2

        # Left knee is extended too much
        left_knee_angle = self.joint_positions[:, self.left_knee_qpos_idx]
        left_knee_extended = left_knee_angle > self.left_knee_min_angle

        return (self._get_lane_terminated() | left_toe_on_ground | left_knee_extended).float()
