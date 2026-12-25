"""Track finite, sampled motions on the Bolt sprinter."""

from pathlib import Path

import numpy as np
import torch
import warp as wp

from .lanes import SprintingEnv
from .motion_library import TERMS, MotionLibrary


class Motion:
    """Validated reference in Bolt joint and body order, with ground at index zero."""

    def __init__(self, path, env, *, velocities=False):
        with np.load(Path(path), allow_pickle=False) as data:
            for field, lookup in (
                ("qpos_names", env.qpos_id_lookup),
                ("dof_names", env.dof_id_lookup),
                ("body_names", env.body_id_lookup),
            ):
                names = [k for k, i in sorted(lookup.items(), key=lambda item: item[1]) if i >= 0]
                if list(data[field]) != names:
                    raise ValueError(f"Reference {field} differs from the loaded Bolt model")
            time = data["time"]
            if len(time) < 2 or not np.allclose(time, np.arange(len(time)) * env.delta_t):
                raise ValueError("Reference must start at zero and match the control rate")
            self.last = len(time) - 1
            for field, shape in (
                ("qpos", (env.num_qpos,)),
                ("qvel", (env.num_dofs,)),
                ("body_pose", (env.num_bodies, 7)),
                *([("body_velocity", (env.num_bodies, 6))] if velocities else []),
            ):
                x = data[field]
                if x.shape != (len(time), *shape) or not np.isfinite(x).all():
                    raise ValueError(f"Invalid reference {field}")
                setattr(self, field, torch.as_tensor(x, dtype=torch.float32, device=env.device))
        self.root = env.root_id
        bodies = ["pelvis", "torso"] + [
            f"{b}_{s}"
            for s in ("r", "l")
            for b in ("femur", "tibia", "calcn", "toes", "humerus", "ulna", "hand")
        ]
        self.ids = torch.tensor([env.body_id_lookup[k] for k in bodies], device=env.device)
        self.sites = self.body_pose.index_select(1, self.ids)

    def features(self, q, frame):
        # Include the next target and the displacement to it. Do not expose absolute track position.
        idx = (frame + 1).clamp_max(self.last)
        target = self.qpos[idx]
        return torch.cat(
            (
                frame[:, None] / self.last,
                target[:, :4],
                target[:, 4:7] - q[:, 4:7],
                target[:, 7:],
                self.qvel[idx],
            ),
            dim=-1,
        )

    def errors(self, q, v, pose, frame):
        ref = self.sites[frame]
        actual = pose.index_select(1, self.ids)
        # World-aligned, pelvis-relative body origins. Squared chord is invariant to quaternion sign.
        relative = actual[:, 1:, :3] - actual[:, :1, :3]
        goal = ref[:, 1:, :3] - ref[:, :1, :3]
        a, b = actual[..., 3:], ref[..., 3:]
        sign = torch.where((a * b).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        dv = v - self.qvel[frame]
        return {
            "position": (relative - goal).square().sum(-1).mean(-1),
            "orientation": 4 * (a - sign * b).square().sum(-1).mean(-1),
            "root": (q[:, 4:7] - self.qpos[frame, 4:7]).square().sum(-1),
            "velocity": dv[:, 3:6].square().sum(-1),
            "joint": (q[:, 7:] - self.qpos[frame, 7:]).square().mean(-1),
            "speed": dv[:, 6:].square().mean(-1),
        }

    @staticmethod
    def rewards(errors):
        # Bolt-specific bandwidths in m, rad, m/s and rad/s.
        return {
            "rew_" + k: torch.exp(-beta * errors[k])
            for k, beta in (
                ("position", 100.0),
                ("orientation", 10.0),
                ("root", 10.0),
                ("velocity", 0.5),
                ("joint", 10.0),
                ("speed", 0.02),
            )
        }


class ImitationEnv(SprintingEnv):
    def __init__(self, *, env_config, **kwargs):
        super().__init__(env_config=env_config, **kwargs)
        self.generalist = env_config.generalist
        if self.generalist:
            paths = env_config.references or (env_config.reference,)
            self.motion = MotionLibrary([Motion(p, self, velocities=True) for p in paths], self)
        else:
            if env_config.references:
                raise ValueError("Multiple references require generalist mode")
            self.motion = Motion(env_config.reference, self)
        self.reward_max = sum(w for w, _ in TERMS.values()) if self.generalist else 1.0
        self.frame = torch.zeros(self.num_worlds, dtype=torch.long, device=self.device)
        self.start_frames = None
        self.max_episode_duration = self.motion.last * self.delta_t
        self.reward_lambdas = dict(
            lambda_position=0.0035,
            lambda_orientation=0.002,
            lambda_root=0.001,
            lambda_velocity=0.0015,
            lambda_joint=0.001,
            lambda_speed=0.001,
        )

        if self.generalist:
            self.reward_lambdas = {"lambda_" + k: 0.01 * w for k, (w, _) in TERMS.items()}

    def _modify_model(self):
        wp.to_torch(self.m.geom_transition_velocity).clamp_min_(0.01)

    def _sample_start_and_reset_sim(self):
        mask = self.reset_tensor[:, 0].bool()
        if not mask.any():
            return
        starts = self.start_frames
        if starts is None:
            starts = (
                self.motion.sample(self.num_worlds)
                if self.generalist
                else torch.randint(self.motion.last, self.frame.shape, device=self.device)
            )
        self.frame = torch.where(mask, starts, self.frame)
        self._apply_starting_state(mask)
        self.joint_positions[mask] = self.motion.qpos[self.frame[mask]]
        self.joint_velocities[mask] = self.motion.qvel[self.frame[mask]]
        self.launch_sim_reset()

    def _pre_step(self):
        self.frame = (
            torch.minimum(self.frame + 1, self.motion.ends[self.frame])
            if self.generalist
            else (self.frame + 1).clamp_max(self.motion.last)
        )

    def at_end(self):
        return self.frame == (self.motion.ends[self.frame] if self.generalist else self.motion.last)

    def _get_obs(self):
        if self.generalist:
            return self.motion.observe(
                self.joint_positions, self.joint_velocities, self.muscle_norm_fiber_lengths, self.frame
            )
        return torch.cat((super()._get_obs(), self.motion.features(self.joint_positions, self.frame)), -1)

    def _compute_raw_reward_dict(self):
        if self.generalist:
            self.reward_dict, self.last_failure, position = self.motion.score(
                self.joint_positions,
                self.joint_velocities,
                self.body_transforms,
                self.body_velocities,
                self.frame,
            )
            self.last_errors = {"position": position}
            return
        self.last_errors = self.motion.errors(
            self.joint_positions, self.joint_velocities, self.body_transforms, self.frame
        )
        self.reward_dict = self.motion.rewards(self.last_errors)

    def failure(self, q, positions, rotations):
        # The clip has no continuation value. The final frame earns its reward before reset.
        drift = (q[:, 4:7] - self.motion.qpos[self.frame, 4:7]).norm(dim=-1)
        return self.lane_terminated(positions, rotations) | (drift > 0.75)

    def _get_terminated(self):
        if not self.generalist:
            self.last_failure = self.failure(self.joint_positions, self.body_positions, self.body_rotations)
        self.last_failure = self.last_failure | self.integration_failed.bool()
        return (self.last_failure | self.at_end()).float()

    def _get_truncated(self):
        return torch.zeros_like(self.frame, dtype=torch.float32)
