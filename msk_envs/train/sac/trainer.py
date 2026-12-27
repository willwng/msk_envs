import math

import torch
import torch.nn.functional as F
import torch.optim as optim

from msk_envs.train.checkpoint import save_checkpoint
from msk_envs.train.nets.gaussian_policy import GaussianPolicy
from msk_envs.train.off_policy import OffPolicyTrainer

from .config import SACConfig


class SACTrainer(OffPolicyTrainer):
    """ FastSAC: squashed Gaussian actor with a learned entropy temperature, distributional critic ensemble """
    algo = "sac"

    # Also run the final step, so the last log/checkpoint lands exactly on num_learning_iterations
    include_final_step = True

    def __init__(self, cfg: SACConfig, **kwargs):
        super().__init__(cfg, **kwargs)
        device = self.device
        self.target_entropy = -self.n_act * cfg.target_entropy_ratio
        self.log_alpha = torch.tensor([math.log(cfg.alpha_init)], requires_grad=True, device=device)
        self.alpha_optimizer = optim.AdamW([self.log_alpha], lr=cfg.alpha_learning_rate, fused=True,
                                           betas=(0.9, 0.95))
        self.actor_metrics.update(policy_entropy=torch.tensor(0.0, device=device),
                                  action_std=torch.tensor(0.0, device=device))

    def _make_actor(self):
        cfg, device = self.cfg, self.device
        action_scale = torch.ones(self.n_act, device=device) * (self.action_high - self.action_low) / 2.0
        action_bias = torch.zeros(self.n_act, device=device) + (self.action_high + self.action_low) / 2.0
        return GaussianPolicy(
            n_obs=self.n_obs,
            n_act=self.n_act,
            hidden_dims=cfg.actor_hidden_dims,
            log_std_max=cfg.log_std_max,
            log_std_min=cfg.log_std_min,
            use_tanh=cfg.use_tanh,
            use_layer_norm=cfg.use_layer_norm,
            device=device,
            action_scale=action_scale,
            action_bias=action_bias,
        )

    def explore(self, norm_obs, dones):
        return self._explore(obs=norm_obs, dones=dones).float()

    def update_critic(self, data):
        cfg = self.cfg
        with self.amp():
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            bootstrap = (truncations | ~dones).float()

            with torch.no_grad():
                next_state_actions, next_state_log_probs = self.actor.get_actions_and_log_probs(next_observations)
                discount = cfg.gamma ** data["next"]["effective_n_steps"]

                target_distributions = self.qnet_target.projection(
                    next_observations,
                    next_state_actions,
                    rewards - discount * bootstrap * self.log_alpha.exp() * next_state_log_probs,
                    bootstrap,
                    discount,
                )
                target_values = self.qnet_target.get_value(target_distributions)
                target_value_max = target_values.max()
                target_value_min = target_values.min()

            q_outputs = self.qnet(observations, actions)
            critic_log_probs = F.log_softmax(q_outputs, dim=-1)
            critic_losses = -torch.sum(target_distributions * critic_log_probs, dim=-1)
            qf_loss = critic_losses.mean(dim=1).sum(dim=0)

        critic_grad_norm = self._optimizer_step(qf_loss, self.q_optimizer, self.qnet)

        alpha_loss = torch.tensor(0.0, device=self.device)
        if cfg.use_autotune:
            self.alpha_optimizer.zero_grad(set_to_none=True)
            with self.amp():
                alpha_loss = (-self.log_alpha.exp() * (next_state_log_probs.detach() + self.target_entropy)).mean()
            self.scaler.scale(alpha_loss).backward()
            self.scaler.unscale_(self.alpha_optimizer)
            self.scaler.step(self.alpha_optimizer)
            self.scaler.update()

        return {
            "qf_loss": qf_loss.detach(),
            "qf_max": target_value_max.detach(),
            "qf_min": target_value_min.detach(),
            "critic_grad_norm": critic_grad_norm.detach(),
            "buffer_rewards": rewards.mean(),
            "alpha_loss": alpha_loss.detach(),
        }

    def update_actor(self, data):
        with self.amp():
            observations = data["observations"]
            actions, log_probs, std = self.actor.sample_with_std(observations)
            # For logging only
            with torch.no_grad():
                action_std = std.mean()
                policy_entropy = -log_probs.mean()

            q_outputs = self.qnet(observations, actions)
            q_probs = F.softmax(q_outputs, dim=-1)
            q_values = self.qnet.get_value(q_probs)
            qf_value = q_values.mean(dim=0)
            actor_loss = (self.log_alpha.exp().detach() * log_probs - qf_value).mean()

        actor_grad_norm = self._optimizer_step(actor_loss, self.actor_optimizer, self.actor)
        return {
            "actor_loss": actor_loss.detach(),
            "actor_grad_norm": actor_grad_norm.detach(),
            "policy_entropy": policy_entropy.detach(),
            "action_std": action_std.detach(),
        }

    def update_metrics(self):
        return {"alpha_value": self.log_alpha.exp().detach().mean()}

    def save(self, path):
        state = {
            **self._checkpoint_state(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
            "q_optimizer_state_dict": self.q_optimizer.state_dict(),
            "alpha_optimizer_state_dict": self.alpha_optimizer.state_dict(),
            "grad_scaler_state_dict": self.scaler.state_dict(),
            "iteration": int(self.global_step),
        }
        save_checkpoint(path, self.global_step, self.cfg, state, logging_helper=self.logging_helper)

    def load_checkpoint(self, path):
        checkpoint = self._load_networks(path)
        self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.q_optimizer.load_state_dict(checkpoint["q_optimizer_state_dict"])
        self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer_state_dict"])
        self.scaler.load_state_dict(checkpoint["grad_scaler_state_dict"])
        return checkpoint["global_step"]
