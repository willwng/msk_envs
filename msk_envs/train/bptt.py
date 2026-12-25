"""Short-horizon policy optimization through Bolt's adaptive sprint dynamics."""
import argparse
import math
from dataclasses import replace
from pathlib import Path

import torch
import warp as wp
from bolt import differentiable as db
from bolt.consts import M_MAX_PENNATION_ANGLE

from msk_envs.envs import make_env
from msk_envs.envs.config import EnvConfigSprinter
from msk_envs.envs.utils.rewards import joint_penalty, mid_lane_reward, velocity_reward
from msk_envs.geometry import FWD_IDX, SIDE_IDX, UP_IDX, compute_ground_height, rotate_vec
from msk_envs.envs.utils.rewards import MIN_ROOT_HEIGHT
from msk_envs.train.hyperparams import SprintConfig
from msk_envs.train.nets.deterministic_policy import DeterministicPolicy


def lane_survival(env, positions, rotations):
    """Smooth continuation weight inside the sprint lane's hard termination boundaries."""
    def ramp(margin, width):
        x = (margin / width).clamp(0., 1.)
        return x.square() * (3. - 2. * x)

    root = positions[:, env.root_id]
    height = root[:, UP_IDX] - compute_ground_height(root, env.ground_rotation)
    weight = ramp(height - MIN_ROOT_HEIGHT, .05)
    for toe in env.toes_ids:
        weight = weight * ramp(env.lane_width - positions[:, toe, SIDE_IDX].abs(), .05)
    fwd = rotate_vec(rotations[:, env.root_id], env.fwd_axis)[:, [FWD_IDX, SIDE_IDX]]
    facing = (torch.nn.functional.normalize(fwd, dim=1) * env.target_facing).sum(-1)
    return weight * ramp(facing - env.cos_angle_threshold, .03)


class SprintRollout:
    """Differentiable sprint observations, dynamics and rewards shared by BPTT and SAPO."""

    @classmethod
    def create(cls, num_envs, device, control_hz=30, *, min_transition=None, env_config=None):
        cfg = SprintConfig(env_config=env_config if env_config is not None else EnvConfigSprinter())
        cfg.env_config.delta_t = 1 / control_hz
        env = make_env(cfg.env_config, num_envs, device, requires_visuals=False, cuda_graph=False)
        return cls(env, min_transition=min_transition)

    def __init__(self, env, *, min_transition=None):
        self.env = env
        model = self.env.m
        if min_transition is not None:
            # Only the differentiable training simulator uses the modified contact material.
            speed = wp.clone(model.geom_transition_velocity)
            wp.to_torch(speed).clamp_min_(min_transition)
            model = replace(model, geom_transition_velocity=speed)
        self._setup_sim(model, env.num_worlds, env.device)
        for term, weight in self.env.reward_lambdas.items():
            if weight and term not in {"lambda_vel", "lambda_mid_lane", "lambda_limit"}:
                raise ValueError(f"Unsupported sprint reward {term}")

    def _setup_sim(self, model, num_envs, device):
        self.sim = db.Simulator(model, num_envs)
        self.com = wp.to_torch(self.env.m.body_mass_center)
        metadata = self.env.m.muscle_metadata.numpy()

        def parameter(name):
            return torch.as_tensor(metadata[name].copy(), device=device)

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

    def observe(self,state):
        fiber=self.fiber_lengths(state)
        return torch.cat((state.activation, fiber, state.motor, state.q[:, self.env.obs_qpos_ids], state.v), dim=1)

    def advance(self, state, action, *, with_survival=False):
        env = self.env
        control = (action.clamp(-1, 1) + 1) * 0.5
        state = self.sim.step(state, control, env.delta_t)
        terms, positions, rotations = self.reward_terms(state)
        reward = sum(terms.values())
        terminated = env.lane_terminated(positions.detach(), rotations.detach())
        truncated = state.integrator_state.time.float() >= env.max_episode_duration
        if with_survival:
            weight = lane_survival(env, positions, rotations).masked_fill(terminated, 0.)
            return state, reward, terminated, truncated, weight
        return state, reward, terminated, truncated

    def reward_terms(self, state):
        """Weighted native sprint rewards and poses for termination at the same state."""
        env = self.env
        poses, velocities = self.sim.contacts.kinematics(state.q, state.v)
        rotations = poses[..., 3:]
        positions = poses[..., :3] + rotate_vec(rotations, self.com.expand_as(poses[..., :3]))
        weights = env.reward_lambdas
        terms = {
            "rew_vel": weights["lambda_vel"] * velocity_reward(velocities, env.root_id, FWD_IDX, linear=True),
            "rew_mid_lane": weights["lambda_mid_lane"] * mid_lane_reward(positions[:, env.root_id]),
            "rew_limit": weights["lambda_limit"] * joint_penalty(self.sim.limit_torques(state.q, state.v)),
        }
        return terms, positions, rotations

    def step(self, state, action):
        state, reward, terminated, truncated = self.advance(state, action)
        return state, reward, terminated | truncated

    def objective(self, actor, horizon):
        obs = self.env.reset()
        state = self.sim.state(self.env.d)
        alive = torch.ones(self.env.num_worlds, dtype=torch.bool, device=obs.device)
        total = obs.new_zeros(self.env.num_worlds)
        for t in range(horizon):
            state, reward, done = self.step(state, actor(obs))
            total = total + torch.where(alive, reward, 0.)
            alive = alive & ~done
            if t + 1 < horizon:
                obs = self.observe(state)
        return total.mean()



class ImitationRollout(SprintRollout):
    """Share reference timing, rewards and resets with the native imitation task."""

    def __init__(self, env):
        self.env = env
        self._setup_sim(env.m, env.num_worlds, env.device)

    def observe(self, state):
        if self.env.generalist:
            return self.env.motion.observe(state.q,state.v,self.fiber_lengths(state),self.env.frame)
        return torch.cat((super().observe(state), self.env.motion.features(state.q, self.env.frame)), -1)

    def advance(self, state, action, *, with_survival=False):
        env = self.env
        control = (action.clamp(-1, 1) + 1) * .5
        state = self.sim.step(state, control, env.delta_t)
        env._pre_step()
        pose, velocity = self.sim.contacts.kinematics(state.q, state.v)
        if env.generalist:
            terms,failed,_ = env.motion.score(state.q,state.v,pose,velocity,env.frame)
            reward = sum(env.reward_lambdas[k.replace("rew_", "lambda_")] * v for k,v in terms.items())
            return state,reward,failed|env.at_end(),torch.zeros_like(failed)
        terms = env.motion.rewards(env.motion.errors(state.q, state.v, pose, env.frame))
        reward = sum(env.reward_lambdas[k.replace("rew_", "lambda_")] * v for k, v in terms.items())
        rotations = pose[..., 3:].detach()
        positions = pose[..., :3].detach() + rotate_vec(rotations, self.com.expand_as(pose[..., :3]))
        done = env.failure(state.q.detach(), positions, rotations) | (env.frame == env.motion.last)
        return state, reward, done, torch.zeros_like(done)

def make_actor(env):
    actor = DeterministicPolicy(env.num_obs(), env.num_actions(), env.num_worlds, hidden_dim=256,
                                std_min=0., std_max=0., device=env.device)
    with torch.no_grad():
        actor.fc_mu[0].bias[:env.num_muscles].fill_(math.atanh(-0.8))  # initial excitation 0.1
    return actor


@torch.no_grad()
def evaluate(env, actor, horizon, seed):
    """Mean undiscounted return on the native environment, including the terminal reward."""
    torch.manual_seed(seed)
    obs = env.reset()
    alive = torch.ones(env.num_worlds, dtype=torch.bool, device=obs.device)
    total = obs.new_zeros(env.num_worlds)
    metrics = {}
    for step in range(1, max(30, horizon) + 1):
        obs, reward, terminated, truncated, _ = env.step(actor(obs))
        total += torch.where(alive, reward, 0.)
        alive &= ~(terminated.bool() | truncated.bool())
        if step in (horizon, 30):
            metrics[step] = (total.mean().item(), alive.sum().item())
    return metrics


def train(args):
    torch.manual_seed(args.seed)
    rollout = SprintRollout.create(args.num_envs, torch.device("cuda:0"))
    actor = make_actor(rollout.env)
    optimizer = torch.optim.Adam(actor.parameters(), lr=args.lr)
    before = evaluate(rollout.env, actor, args.horizon, args.seed + 1)
    torch.manual_seed(args.seed)
    for i in range(args.updates):
        optimizer.zero_grad(set_to_none=True)
        loss = -rollout.objective(actor, args.horizon)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        print(f"update={i+1} return={-loss.item():.6f} grad_norm={norm.item():.6g}")
    after = evaluate(rollout.env, actor, args.horizon, args.seed + 1)
    for step, (old_return, old_alive) in before.items():
        new_return, new_alive = after[step]
        print(f"Native {step}-step mean return {old_return:.6f} -> {new_return:.6f}, "
              f"active worlds {old_alive} -> {new_alive} of {args.num_envs}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(algo="bptt", actor_state_dict=actor.state_dict(), obs_normalizer_state={},
                    args=dict(num_envs=args.num_envs, actor_hidden_dim=actor.hidden_dim,
                              std_min=0., std_max=0., use_layer_norm=True)), args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--horizon", type=int, default=2)
    parser.add_argument("--updates", type=int, default=35)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("models/sprint_bptt.pt"))
    args = parser.parse_args()
    if min(args.num_envs, args.horizon, args.updates) <= 0:
        parser.error("num-envs, horizon and updates must be positive")
    wp.set_device("cuda:0")
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        train(args)
