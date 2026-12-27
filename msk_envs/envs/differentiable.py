import math
from dataclasses import replace

import bolt.differentiable as dbolt
import torch
import warp as wp
from bolt._src.torch_util import torch_scope
from bolt.consts import M_MAX_PENNATION_ANGLE

from msk_envs.geometry import rotate_vec

from .imitation import ImitationEnv
from .lanes import SprintingEnv


class DifferentiableRollout:
    """ Advance Bolt states with gradients through the task observations and rewards """

    def __init__(self, env: SprintingEnv, min_transition: float | None = None):
        if not env.is_adaptive:
            raise ValueError("SAPO requires an adaptive integrator. Use EULER_ADAPTIVE or RK_MERSON_ADAPTIVE.")
        self.env = env
        if isinstance(env, ImitationEnv):
            if min_transition != 0.01:
                raise ValueError("Imitation uses smooth friction at 0.01 m/s")
        elif type(env) is SprintingEnv:
            for term, weight in env.reward_lambdas.items():
                if weight and term not in {"lambda_vel", "lambda_mid_lane", "lambda_limit"}:
                    raise ValueError(f"Unsupported sprint reward {term}")
        else:
            raise ValueError("Differentiable rollouts require sprint or imitation")

        with torch_scope(env.device):
            model = env.m
            if min_transition is not None and not isinstance(env, ImitationEnv):
                speed = wp.clone(model.geom_transition_velocity)
                wp.to_torch(speed).clamp_min_(min_transition)
                model = replace(model, geom_transition_velocity=speed)
            self.sim = dbolt.Simulator(model, env.num_worlds)
        self.com = wp.to_torch(self.env.m.body_mass_center)
        metadata = self.env.m.muscle_metadata.numpy()

        def parameter(name):
            return torch.as_tensor(metadata[name].copy(), device=env.device)

        self.optimal = parameter("optimal_fiber_length")
        self.slack = parameter("tendon_slack_length")
        self.height = self.optimal * parameter("optimal_pennation_angle").sin()
        self.minimum_at = self.sim._min_fiber * self.optimal * math.cos(M_MAX_PENNATION_ANGLE)

    def fiber_lengths(self, state):
        # Only compliant muscles store normalized fiber length in the state.
        sim = self.sim
        length = sim._muscle_stage(state.q, state.v, state.activation, state.fiber)[2]
        along = length - self.slack
        rigid = torch.linalg.vector_norm(torch.stack((along, self.height.expand_as(along))), dim=0)
        rigid = torch.where(along >= self.minimum_at, rigid / self.optimal, sim._min_fiber)
        return torch.where(sim._elastic, state.fiber, rigid.clamp(sim._min_fiber, sim._max_fiber))

    def observe(self, state):
        return self.env.observe(state.q, state.v, state.activation, self.fiber_lengths(state), state.motor)

    def advance(self, state, action):
        env = self.env
        env._pre_step()
        state = self.sim.step(state, env.excitations(action), env.delta_t)
        poses, velocities = self.sim.contacts.kinematics(state.q, state.v)
        if isinstance(env, ImitationEnv):
            terms, failed, _ = env.tracking_rewards(state.q, state.v, poses, velocities)
            terminated = failed | env.at_end()
            truncated = torch.zeros_like(terminated)
        else:
            rotations = poses[..., 3:]
            positions = poses[..., :3] + rotate_vec(rotations, self.com.expand_as(poses[..., :3]))
            limits = self.sim.limit_torques(state.q, state.v)
            terms = env.lane_rewards(velocities, positions[:, env.root_id], limits)
            terminated = env.lane_terminated(positions.detach(), rotations.detach())
            truncated = state.integrator_state.time.float() >= env.max_episode_duration
        reward = sum(env.scale_rewards(terms).values())
        return state, reward, terminated, truncated
