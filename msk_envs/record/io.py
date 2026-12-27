"""
Animation files read by the dashboard and Blender.
Positions are y up, and rotations are (x, y, z, w) quats

Animation files are JSON with optional gzip compression:
    {
      "format": "msk_animation",
      "fps": 100.0,
      "scene_settings": {...},
      "visuals":       [{"mesh_file", "scale"}],
      "colliders":     [{"name", "geom_type", "size"}],
      "muscles":       [{"name", "max_isometric_force", "optimal_fiber_length", "num_points"}],
      "wrap_surfaces": [{"name", "wrap_type", "size", "half_length"}],
      "frames": [{
          "time",
          "visuals":       [[px, py, pz, qx, qy, qz, qw]],           # per visual
          "colliders":     [[px, py, pz, qx, qy, qz, qw, contact force]],
          "wrap_surfaces": [[px, py, pz, qx, qy, qz, qw]],
          "muscle_points": [x, y, z, ...],     # every muscle's polyline in order
          "muscles": {"activation": [...], "excitation": [...], "actuation": [...], "path_length": [...],
                      "fiber_length": [...], "tendon_length": [...]},  # per muscle
          "arrows": [{"start", "direction"}],
          "cam_pos": [x, y, z], "foot_l_pos": [x, y, z], "foot_r_pos": [x, y, z]
      }]
    }
"""
import gzip
import json

import numpy as np

FORMAT = "msk_animation"

MUSCLE_FRAME_FIELDS = ("activation", "excitation", "actuation", "path_length", "fiber_length", "tendon_length")
""" Per-muscle values stored in each frame """


def _open(path: str, mode: str):
    return gzip.open(path, mode + "t") if str(path).endswith(".gz") else open(path, mode)


def load_animation(path: str) -> dict:
    with _open(path, "r") as f:
        anim = json.load(f)
    if not isinstance(anim, dict) or anim.get("format") != FORMAT:
        raise ValueError(f"Expected an MSK animation in {path}")
    return anim


def save_trajectory(data: dict, path: str) -> None:
    with _open(path, "w") as f:
        f.write(json.dumps(data, separators=(",", ":")))


def trajectory_fps(frames: list[dict], default: float = 30.0) -> float:
    """ Average over the recording (fixed-step frame times may be quantized) """
    if len(frames) < 2:
        return default
    duration = frames[-1]["time"] - frames[0]["time"]
    return (len(frames) - 1) / duration if duration > 0 else default


def continuous_quats(q: np.ndarray) -> np.ndarray:
    """
    Flip the signs of quaternions [n_frames, ..., 4] (in place, any component order) so that consecutive frames
    interpolate the short way
    """
    for i in range(1, len(q)):
        flip = np.sum(q[i] * q[i - 1], axis=-1) < 0.0
        q[i][flip] *= -1.0
    return q
