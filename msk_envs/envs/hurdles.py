"""
According to worldathletics:
    The distance between each hurdle in the men’s 110m hurdles is 9.14m (30 feet).
    The exceptions are the first and last hurdles:
        there is a distance of 13.72m (45 feet) to the first hurdle
        and 14.02m (46 feet) from the final hurdle to the finish.
    The height of each hurdle in the men’s 110m hurdles is 106.7cm
"""

import bolt
import torch
import warp as wp

from msk_envs.geometry import FWD_IDX, build_axis

from .config import EnvConfig
from .lanes import LanesEnv

HURDLE_START_HEIGHT = 0.7
HURDLE_END_HEIGHT = 1.0
HURDLE_POSITIONS = [13.72 + i * 9.14 for i in range(10)]
HURDLE_HEIGHTS = [HURDLE_START_HEIGHT + i * (HURDLE_END_HEIGHT - HURDLE_START_HEIGHT) / 9 for i in range(10)]


class HurdlesEnv(LanesEnv):
    target_dir = build_axis(FWD_IDX, 1.0)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hurdle_positions = torch.tensor(HURDLE_POSITIONS, device=self.device, dtype=torch.float32)
        self.hurdle_heights = torch.tensor(HURDLE_HEIGHTS, device=self.device, dtype=torch.float32)

    def _add_colliders(self, env_config: EnvConfig) -> None:
        colliders = self.load_result.colliders

        hurdle_width = 0.7
        hurdle_thickness = 0.035
        for hurdle_position, hurdle_height in zip(HURDLE_POSITIONS, HURDLE_HEIGHTS, strict=True):
            hurdle_top = bolt.UserGeomData(
                name=f"hurdle_top_{hurdle_position}",
                body_name=bolt.GROUND,
                geom_type=bolt.GeomType.CAPSULE,
                transform=wp.transform(wp.vec3(hurdle_position, hurdle_height, 0.0), wp.quat_identity(dtype=float)),
                size=wp.vec3(hurdle_thickness * 2.0, hurdle_width, hurdle_thickness * 2.0),
                priority=9,
            )
            hurdle_side1 = bolt.UserGeomData(
                name=f"hurdle_side1_{hurdle_position}",
                body_name=bolt.GROUND,
                geom_type=bolt.GeomType.CAPSULE,
                transform=wp.transform(
                    wp.vec3(hurdle_position, hurdle_height / 2.0, -hurdle_width),
                    wp.quat(0.707, 0.0, 0.0, 0.707)
                ),
                size=wp.vec3(hurdle_thickness, hurdle_height / 2.0, hurdle_thickness),
                priority=9,
            )
            hurdle_side2 = bolt.UserGeomData(
                name=f"hurdle_side2_{hurdle_position}",
                body_name=bolt.GROUND,
                geom_type=bolt.GeomType.CAPSULE,
                transform=wp.transform(
                    wp.vec3(hurdle_position, hurdle_height / 2.0, hurdle_width),
                    wp.quat(0.707, 0.0, 0.0, 0.707)
                ),
                size=wp.vec3(hurdle_thickness, hurdle_height / 2.0, hurdle_thickness),
                priority=9,
            )
            hurdle_bot1 = bolt.UserGeomData(
                name=f"hurdle_bot1_{hurdle_position}",
                body_name=bolt.GROUND,
                geom_type=bolt.GeomType.CAPSULE,
                transform=wp.transform(
                    wp.vec3(hurdle_position - hurdle_height / 2.0, hurdle_thickness, -hurdle_width),
                    wp.quat(0.0, 0.70710678, 0.0, 0.70710678)
                ),
                size=wp.vec3(hurdle_thickness, hurdle_height / 2.0, hurdle_thickness),
                priority=9,
            )
            hurdle_bot2 = bolt.UserGeomData(
                name=f"hurdle_bot2_{hurdle_position}",
                body_name=bolt.GROUND,
                geom_type=bolt.GeomType.CAPSULE,
                transform=wp.transform(
                    wp.vec3(hurdle_position - hurdle_height / 2.0, hurdle_thickness, hurdle_width),
                    wp.quat(0.0, 0.70710678, 0.0, 0.70710678)
                ),
                size=wp.vec3(hurdle_thickness, hurdle_height / 2.0, hurdle_thickness),
                priority=9,
            )
            colliders.append(bolt.convert_user_collider(hurdle_top))
            colliders.append(bolt.convert_user_collider(hurdle_side1))
            colliders.append(bolt.convert_user_collider(hurdle_side2))
            colliders.append(bolt.convert_user_collider(hurdle_bot1))
            colliders.append(bolt.convert_user_collider(hurdle_bot2))

    def observe(self, q, v, activations, fiber_lengths, motors) -> torch.Tensor:
        offsets = self.hurdle_positions - self.root_pos[:, FWD_IDX, None]
        distance, index = offsets.masked_fill(offsets < 0, torch.inf).min(dim=1, keepdim=True)
        height = self.hurdle_heights[index]
        passed = distance.isinf()
        return super().observe(q, v, activations, fiber_lengths, motors,
                               suffix=(distance.masked_fill(passed, 0), height.masked_fill(passed, 0)))
