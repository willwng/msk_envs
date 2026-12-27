from dataclasses import asdict

import numpy as np

from .io import FORMAT, MUSCLE_FRAME_FIELDS, continuous_quats, trajectory_fps
from .frame_data import AnimationFrame


def _round(values) -> list:
    return np.round(np.asarray(values, dtype=np.float64), 5).tolist()


def _transforms(frames, key):
    transforms = np.empty((len(frames), len(getattr(frames[0], key)), 7))
    for i, frame in enumerate(frames):
        objects = getattr(frame, key)
        if len(objects) != transforms.shape[1]:
            raise ValueError(f"The number of {key} changed at frame {i}")
        for j, obj in enumerate(objects):
            transforms[i, j, :3] = obj.pos
            transforms[i, j, 3:] = obj.rot
    continuous_quats(transforms[..., 3:])
    return transforms


def create_animation(frames: list[AnimationFrame]) -> dict:
    if not frames:
        raise ValueError("Cannot create an animation without frames")

    first = frames[0]
    visuals = _transforms(frames, "visuals")
    colliders = _transforms(frames, "colliders")
    wraps = _transforms(frames, "wrap_surfaces")
    com = np.array([frame.kinetic_data.com for frame in frames])
    point_counts = [len(m.points) for m in first.muscles]

    samples = []
    for i, frame in enumerate(frames):
        if [len(m.points) for m in frame.muscles] != point_counts:
            raise ValueError(f"Muscle point counts changed at frame {i}")
        points = [point for muscle in frame.muscles for point in muscle.points]
        forces = [c.contact_force for c in frame.colliders]
        samples.append({
            "time": frame.time,
            "visuals": _round(visuals[i]),
            "colliders": _round(np.column_stack((colliders[i], forces))),
            "wrap_surfaces": _round(wraps[i]),
            "muscle_points": _round(np.ravel(points)),
            "muscles": {key: _round([getattr(m, key) for m in frame.muscles]) for key in MUSCLE_FRAME_FIELDS},
            "arrows": [arrow.to_dict() for arrow in frame.arrows],
            "cam_pos": _round(com[max(0, i - 5):i + 6].mean(axis=0)),
            "foot_l_pos": _round(frame.kinetic_data.foot_pos_l),
            "foot_r_pos": _round(frame.kinetic_data.foot_pos_r),
        })

    return {
        "format": FORMAT,
        "fps": trajectory_fps(samples),
        "scene_settings": asdict(first.scene_settings),
        "visuals": [{"mesh_file": v.mesh_file, "scale": list(v.scale)} for v in first.visuals],
        "colliders": [{"name": c.name, "geom_type": c.geom_type, "size": c.scale} for c in first.colliders],
        "muscles": [{"name": m.name, "max_isometric_force": m.max_isometric_force,
                     "optimal_fiber_length": m.optimal_fiber_length, "num_points": len(m.points)}
                    for m in first.muscles],
        "wrap_surfaces": [{"name": w.name, "wrap_type": w.wrap_type, "size": w.size, "half_length": w.half_length}
                          for w in first.wrap_surfaces],
        "frames": samples,
    }
