import copy
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.utils._pytree import tree_map

from msk_envs.train.checkpoint import save_checkpoint
from msk_envs.train.evaluation import evaluate_policy, evaluation_rng
from msk_envs.train.logging import make_logging_helper
from msk_envs.train.nets.gaussian_policy import GaussianPolicy
from msk_envs.train.nets.mlp import hidden_layers
from msk_envs.train.nets.normalizers import EmpiricalNormalization

from .config import SAPOConfig


class RolloutBatch(NamedTuple):
    obs: torch.Tensor
    normalized_obs: torch.Tensor
    soft_rewards: torch.Tensor
    next_values: torch.Tensor
    done: torch.Tensor
    entropy: torch.Tensor
    rewards: torch.Tensor


def td_lambda(rewards, next_values, done, gamma, lam):
    """Values are zero at true terminals and evaluated before reset at timeouts."""
    targets = torch.empty_like(rewards)
    tail = next_values[-1]
    for t in reversed(range(len(rewards))):
        boot = next_values[t]
        mixed = torch.where(done[t], boot, torch.lerp(boot, tail, lam))
        tail = rewards[t] + gamma * mixed
        targets[t] = tail
    return targets


def clip_actions(grad, stats):
    # A float32 sum of squares can overflow even for finite action gradients.
    norms = grad.double().norm(dim=-1)
    finite = norms.isfinite()
    median = norms.masked_fill(~finite, torch.nan).nanmedian()
    norms = norms.masked_fill(~finite, 0.0)
    cap = 2 * median
    stats.append(torch.stack((median, norms.max(), (norms > cap).double().mean(), (~finite).sum())))
    # Drop only invalid action derivatives. An entirely invalid batch fails the
    # global finite check because its median is NaN.
    scale = (cap / norms.clamp_min(1e-30)).clamp_max(1)
    return grad.masked_fill(~finite[:, None], 0.0) * scale.to(grad.dtype).unsqueeze(-1)


def reset_rows(old, fresh, done):
    """Replace complete worlds, cutting only their paths through autograd."""

    def choose(a, b):
        mask = done.view(-1, *([1] * (a.ndim - 1)))
        return torch.where(mask, b, a)

    return tree_map(choose, old, fresh)


def critic(n_obs, widths, norm_after_activation):
    layers = hidden_layers(n_obs, widths, norm_after_activation=norm_after_activation)
    return nn.Sequential(*layers, nn.Linear(widths[-1], 1))


class SAPOTrainer:
    algo = "sapo"

    def __init__(self, cfg: SAPOConfig, envs=None, eval_envs=None, paths=None, device=None, *, rollout=None):
        self.cfg = cfg
        self.paths = paths
        self.eval_envs = eval_envs
        self.writer = None
        if rollout is None:
            from msk_envs.envs.differentiable import DifferentiableRollout

            speed = cfg.transition_speed if cfg.contact == "smooth" else None
            rollout = DifferentiableRollout(envs, min_transition=speed)
        self.rollout = rollout
        env = rollout.env
        self.envs = env
        self.device = env.device
        self.updates = 0
        self.obs_clip = 10.0
        self.normalizer = EmpiricalNormalization(env.num_obs(), env.device)
        options = {
            "log_std_min": cfg.log_std_min,
            "log_std_max": cfg.log_std_max,
            "use_tanh": True,
            "use_layer_norm": True,
            "log_std_mode": cfg.log_std_mode,
            "stable_tanh": cfg.stable_tanh,
            "norm_after_activation": cfg.norm_after_activation,
        }
        self.actor_args = dict(actor_hidden_dims=cfg.actor_hidden_dims, **options)
        self.actor = GaussianPolicy(
            env.num_obs(),
            env.num_actions(),
            hidden_dims=cfg.actor_hidden_dims,
            zero_std_head=cfg.zero_std_head,
            device=env.device,
            **options,
        )
        with torch.no_grad():
            head = self.actor.fc_mu[0]
            if cfg.mean_weight_range:
                head.weight.uniform_(-cfg.mean_weight_range, cfg.mean_weight_range)
            head.bias[: env.num_muscles].fill_(cfg.muscle_bias)
            head.bias[env.num_muscles :].fill_(cfg.motor_bias)
        self.ema = copy.deepcopy(self.actor).requires_grad_(False).eval()
        self.critics = nn.ModuleList([
            critic(env.num_obs(), cfg.critic_hidden_dims, cfg.norm_after_activation) for _ in range(2)
        ]).to(env.device)
        betas = (0.7, 0.95)
        optimizer = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
        self.actor_opt = optimizer(self.actor.parameters(), lr=cfg.lr, betas=betas)
        self.value_opt = optimizer(
            self.critics.parameters(),
            lr=cfg.critic_lr,
            betas=betas if cfg.optimizer == "adamw" else (0.9, 0.999),
        )
        self.log_alpha = nn.Parameter(torch.tensor(math.log(cfg.initial_alpha), device=env.device))
        self.target_entropy = cfg.entropy_per_action * env.num_actions()
        self.alpha_opt = optimizer([self.log_alpha], lr=cfg.alpha_lr, betas=betas)
        self.normalizer.update(env.reset())
        self.state = self.rollout.sim.state(env.d)

    def normalize(self, obs):
        return self.normalizer.normalize(obs).clamp(-self.obs_clip, self.obs_clip)

    def reset_done(self, state, done):
        with torch.no_grad():
            self.envs._perform_reset(done)
            fresh = self.rollout.sim.state(self.envs.d)
        return reset_rows(state, fresh, done)

    def values(self, obs):
        return torch.cat([net(obs) for net in self.critics], dim=-1)

    def training_reward(self, reward, entropy):
        bonus = (entropy - self.target_entropy) / (2 * abs(self.target_entropy))
        return reward * 100 + self.log_alpha.detach().exp() * bonus

    def window(self, stats):
        cfg = self.cfg
        state = self.state
        obs = self.rollout.observe(state)
        discount = obs.new_ones(obs.shape[0])
        objective = obs.new_zeros(obs.shape[0])
        batch = []
        self.critics.requires_grad_(False)
        for t in range(cfg.horizon):
            x = self.normalize(obs)
            action, log_prob = self.actor.get_actions_and_log_probs(x)
            action.register_hook(lambda grad: clip_actions(grad, stats))
            state, reward, terminated, timeout = self.rollout.advance(state, action)
            done = terminated | timeout
            final_obs = self.rollout.observe(state)
            values = self.values(self.normalize(final_obs))
            values = values.masked_fill(terminated[:, None], 0.0)
            entropy = -log_prob
            soft = self.training_reward(reward, entropy)
            end = done | (t + 1 == cfg.horizon)
            objective = objective + discount * (soft + cfg.gamma * end * values.mean(-1))
            discount = torch.where(done, 1.0, discount * cfg.gamma)
            batch.append(RolloutBatch(
                obs.detach(), x.detach(), soft.detach(), values.detach().amin(-1),
                done, entropy.detach(), reward.detach(),
            ))
            obs = final_obs
            if done.any():
                state = self.reset_done(state, done)
                obs = self.rollout.observe(state)
        self.state = tree_map(torch.Tensor.detach, state)
        rollout = RolloutBatch(*(torch.stack(field) for field in zip(*batch)))
        return -objective.mean() / cfg.horizon, rollout

    def update_actor(self, loss):
        cfg = self.cfg
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.actor_clip, error_if_nonfinite=True)
        if cfg.decay_updates:
            fraction = min(1.0, self.updates / cfg.decay_updates)
            for opt, lr in ((self.actor_opt, cfg.lr), (self.value_opt, cfg.critic_lr)):
                opt.param_groups[0]["lr"] = lr + (cfg.final_lr - lr) * fraction
        self.actor_opt.step()
        self.updates += 1
        rate = cfg.ema_rate if cfg.ema_rate is not None else max(0.001, 9 / (10 + self.updates))
        with torch.no_grad():
            for shadow, param in zip(self.ema.parameters(), self.actor.parameters()):
                shadow.lerp_(param, rate)
        return norm

    def update(self):
        stats = []
        self.actor_opt.zero_grad(set_to_none=True)
        loss, batch = self.window(stats)
        norm = self.update_actor(loss)
        self.normalizer.update(batch.obs.flatten(0, 1))
        value_loss = self.fit_critics(batch)
        alpha = self.update_alpha(batch.entropy)

        med, peak, clipped, invalid = torch.stack(stats).unbind(1)
        return {
            "reward": batch.rewards.mean(),
            "resets": batch.done.sum(),
            "actor_loss": loss.detach(),
            "critic_loss": value_loss,
            "alpha": alpha,
            "entropy": batch.entropy.mean(),
            "grad": norm,
            "action_median": med.median(),
            "action_max": peak.max(),
            "clipped": clipped.mean(),
            "invalid": invalid.sum(),
        }

    def fit_critics(self, batch):
        self.critics.requires_grad_(True)
        x = batch.normalized_obs
        targets = td_lambda(batch.soft_rewards, batch.next_values, batch.done, self.cfg.gamma, self.cfg.lam)
        if self.cfg.critic_batches > 1:
            x = x.flatten(0, 1)
            targets = targets.flatten()
        for _ in range(self.cfg.critic_epochs):
            if self.cfg.critic_batches == 1:
                batches = [slice(None)]
            else:
                indices = torch.randperm(len(x), device=x.device)
                batches = indices.chunk(self.cfg.critic_batches)
            for idx in batches:
                pred = self.values(x[idx])
                value_loss = (pred - targets[idx].unsqueeze(-1)).square().mean()
                self.value_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critics.parameters(), self.cfg.critic_clip, error_if_nonfinite=True)
                self.value_opt.step()
        return value_loss.detach()

    def update_alpha(self, entropy):
        self.alpha_opt.zero_grad(set_to_none=True)
        (self.log_alpha.exp() * (entropy.mean() - self.target_entropy)).backward()
        nn.utils.clip_grad_norm_([self.log_alpha], 0.5, error_if_nonfinite=True)
        self.alpha_opt.step()
        return self.log_alpha.detach().exp()

    def evaluate(self, *, record: bool = False) -> tuple[float, float]:
        def policy(obs):
            return self.ema.explore(self.normalize(obs), deterministic=True)

        with evaluation_rng(self.device, self.cfg.eval_seed):
            return evaluate_policy(self.eval_envs, policy, self.cfg, self.paths, self.updates, self.device,
                                   self.writer, record=record)

    def train(self):
        cfg = self.cfg
        if self.paths is not None:
            self.writer = make_logging_helper(self.paths, self.device, cfg.num_envs, cfg.num_learning_iterations).writer
        try:
            for step in range(1, cfg.num_learning_iterations + 1):
                metrics = self.update()
                if step == 1 or step % cfg.logging_interval == 0:
                    scalars = {k: v.item() for k, v in metrics.items()}
                    print(f"update={step}", *(f"{k}={v:.6g}" for k, v in scalars.items()), flush=True)
                    if self.writer is not None:
                        for k, v in scalars.items():
                            self.writer.add_scalar(f"Train/{k}", v, step)
                if self.paths and (step % cfg.save_interval == 0 or step == cfg.num_learning_iterations):
                    save_checkpoint(self.paths.checkpoint(step), step, cfg, self.checkpoint())
                if self.eval_envs is not None:
                    if cfg.eval_freq > 0 and step % cfg.eval_freq == 0:
                        self.evaluate()
                    if self.paths and cfg.record_freq > 0 and step % cfg.record_freq == 0:
                        self.evaluate(record=True)
        finally:
            if self.writer is not None:
                self.writer.close()
                self.writer = None

    def checkpoint(self):
        return {
            "algo": self.algo,
            "actor_state_dict": self.ema.state_dict(),
            "obs_normalizer_state": self.normalizer.state_dict(),
            "args": dict(
                self.actor_args,
                actor_clip=self.cfg.actor_clip,
                obs_norm_clip=self.obs_clip,
                obs_norm_eps=self.normalizer.eps,
                control_hz=round(1 / self.envs.delta_t),
                contact=self.cfg.contact,
                transition_speed=self.cfg.transition_speed,
            ),
        }
