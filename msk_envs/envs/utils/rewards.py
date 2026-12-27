import torch

from msk_envs.geometry import (
    FWD_IDX,
    SIDE_IDX,
    UP_IDX,
    compute_ground_height,
    rotate_vec,
)

MIN_ROOT_HEIGHT = 0.6
""" Root height (above the ground) below which an episode terminates """


def velocity_reward(body_velocities, body_id: int, coord_idx: int, linear: bool):
    """ Copy the velocity before the simulator advances or resets. """
    idx = coord_idx + 3 if linear else coord_idx
    return body_velocities[:, body_id, idx].clone()


def mid_lane_reward(deviation: torch.Tensor, weight: float = 2.5):
    """ Reward for staying near the lane center on straight and curved tracks. """
    return torch.exp(-weight * deviation.square())


def joint_penalty(torques: torch.Tensor, squared: bool = False):
    return (torques.square() if squared else torques.abs()).sum(dim=1)


def muscle_passive_penalty(muscle_passive_multipliers: torch.Tensor, threshold: float, squared: bool = False):
    excess = (muscle_passive_multipliers - threshold).clamp_min(0.0)
    return (excess.square() if squared else excess.abs()).sum(dim=1)


def facing_direction(rotation, forward_axis, target, cos_threshold, eps=0.0):
    forward = rotate_vec(rotation, forward_axis)[:, [FWD_IDX, SIDE_IDX]]
    norm = forward.norm(dim=1, keepdim=True)
    if eps:
        norm = norm + eps
    return ((forward / norm) * target).sum(dim=1) >= cos_threshold


def has_fallen(root_pos: torch.Tensor, ground_rotation: torch.Tensor, min_root=MIN_ROOT_HEIGHT):
    height = root_pos[:, UP_IDX] - compute_ground_height(root_pos, ground_rotation)
    return height < min_root


def tolerance(x, bounds=(0.0, 0.0), margin=0.0, value_at_margin=0.1):
    """ Linear falloff outside the bounds. """
    lower, upper = bounds
    if margin == 0:
        return ((lower <= x) & (x <= upper)).to(x.dtype)
    distance = torch.where(x < lower, lower - x, x - upper).clamp_min(0.0)
    return (1.0 - (1.0 - value_at_margin) * (distance / margin)).clamp_min(0.0)
