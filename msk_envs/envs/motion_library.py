"""DiffNeuSim-style tracking goals and rewards for Bolt's Y-up sprinter."""

import torch

from msk_envs.geometry import rotate_vec

# Weight and exponential coefficient. Perfect tracking yields 1.21 before normalization.
TERMS = {
    "qpos": (0.1, 10.0),
    "qvel": (0.1, 2.0),
    "root_pos": (0.1, 10.0),
    "root_vel": (0.1, 10.0),
    "rpos": (0.6, 100.0),
    "rquat": (0.01, 10.0),
    "rvel_rot": (0.1, 0.1),
    "rvel_lin": (0.1, 0.1),
}


def inverse(q):
    return torch.cat((-q[..., :3], q[..., 3:]), -1)


def relative_rotation(a, b):
    """Shortest rotation vector of inverse(a) * b for xyzw unit quaternions."""
    u, v = a[..., :3], b[..., :3]
    xyz = a[..., 3:] * v - b[..., 3:] * u - torch.linalg.cross(u, v)
    w = (a * b).sum(-1, keepdim=True)
    xyz = torch.where(w < 0, -xyz, xyz)
    length = xyz.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(length, w.abs().clamp_min(1e-12))
    scale = torch.where(length > 1e-7, angle / length.clamp_min(1e-7), 2.0)
    return xyz * scale, xyz, w.abs()


def root_tracking_failed(displacement, angle, max_distance):
    """Compare pelvis translation (m) and orientation (rad) with the current reference."""
    return (displacement[:, 1].abs() > 0.4) | (displacement.norm(dim=-1) > max_distance) | (angle > 1.0)


def root_velocity(q, v):
    # Bolt stores [angular, linear] in world axes. DiffNeuSim uses the pelvis frame.
    rot = inverse(q[:, :4])
    return torch.cat((rotate_vec(rot, v[:, :3]), rotate_vec(rot, v[:, 3:6])), -1)


class MotionLibrary:
    def __init__(self, clips, env):
        if env.delta_t != 0.01:
            raise ValueError("Generalist references require 100 Hz")
        device = env.device
        lengths = torch.tensor([c.last + 1 for c in clips], device=device)
        self.lengths = lengths
        self.offsets = lengths.cumsum(0) - lengths
        self.last = max(c.last for c in clips)
        self.ends = torch.repeat_interleave(self.offsets + lengths - 1, lengths)
        names = ["pelvis", "torso", "torso"]
        for group in (("humerus", "ulna", "hand"), ("femur", "tibia", "talus", "toes")):
            names.extend(f"{b}_{s}" for s in ("l", "r") for b in group)
        self.ids = torch.tensor([env.body_id_lookup[n] for n in names], device=device)
        self.offset = torch.zeros(len(names), 3, device=device)
        self.offset[2] = torch.tensor([-0.02, 0.17, 0.0], device=device)  # sprinter_model.osim head sphere
        self.qpos = torch.cat([c.qpos for c in clips])
        self.qvel = torch.cat([c.qvel for c in clips])
        self.local = root_velocity(self.qpos, self.qvel)
        self.ref = self.quantities(
            torch.cat([c.body_pose for c in clips]), torch.cat([c.body_velocity for c in clips])
        )
        frames = torch.arange(len(self.qpos), device=device)
        future = torch.minimum(frames[:, None] + torch.arange(20, 81, 20, device=device), self.ends[:, None])
        pos = self.qpos[:, 4:7]
        vel = torch.cat((self.qvel[:, 3:6], self.local[:, :3]), -1)
        sites = self.ref[0].flatten(1)
        look = torch.cat((pos[future] - pos[:, None], vel[future] - vel[:, None], sites[future]), -1)
        per_frame = lengths.repeat_interleave(lengths)
        phase = (frames - self.offsets.repeat_interleave(lengths)) / per_frame
        self.goal = torch.cat((sites, look.flatten(1), phase[:, None]), -1)

    def sample(self, n):
        clip = torch.randint(len(self.lengths), (n,), device=self.qpos.device)
        return self.offsets[clip] + (torch.rand(n, device=self.qpos.device) * (self.lengths[clip] - 1)).long()

    def observe(self, q, v, fiber, frame):
        return torch.cat(
            (q[:, 5:6], q[:, :4], q[:, 7:], root_velocity(q, v), v[:, 6:], fiber, self.goal[frame]), -1
        )

    def quantities(self, pose, velocity):
        sites = pose.index_select(1, self.ids)
        twist = velocity.index_select(1, self.ids)
        rot = sites[..., 3:]
        off = rotate_vec(rot, self.offset[None])
        p = sites[..., :3] + off
        w = twist[..., :3]
        v = twist[..., 3:] + torch.linalg.cross(w, off)
        root = rot[:, :1].expand_as(rot[:, 1:])
        log, xyz, scalar = relative_rotation(root, rot[:, 1:])
        # Preserve MuscleMimic's relative velocity conventions, including the forward root rotation.
        ang = rotate_vec(torch.cat((-xyz, scalar), -1), w[:, 1:]) - w[:, :1]
        lin = rotate_vec(root, v[:, :1] - v[:, 1:])
        return p[:, 1:] - p[:, :1], log, ang, lin

    def score(self, q, v, pose, velocity, frame):
        ref = self.qpos[frame]
        angle = relative_rotation(ref[:, :4], q[:, :4])[0].norm(dim=-1)
        local = root_velocity(q, v)
        diff = q[:, 4:] - ref[:, 4:]
        dv = torch.cat((local[:, :3] - self.local[frame, :3], v[:, 3:] - self.qvel[frame, 3:]), -1)
        errors = dict(
            qpos=diff.square().mean(-1) + angle,
            qvel=dv.square().mean(-1),
            root_pos=diff[:, :3].square().mean(-1),
            root_vel=(local - self.local[frame]).square().mean(-1),
        )
        for key, x, target in zip(
            ("rpos", "rquat", "rvel_rot", "rvel_lin"), self.quantities(pose, velocity), self.ref
        ):
            delta = x - target[frame]
            errors[key] = delta.square().mean((1, 2))
            if key == "rpos":
                site = delta.norm(dim=-1).mean(-1)
        failed = (
            (site > 1)
            | root_tracking_failed(diff[:, :3], angle, max_distance=1.0)
            | (v.abs().amax(-1) > 60)
        )
        terms = {"rew_" + k: torch.exp(-beta * errors[k]) for k, (_, beta) in TERMS.items()}
        return terms, failed, 3 * errors["rpos"]
