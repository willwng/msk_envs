import torch
import torch.nn.functional as F
import torch.optim as optim

from msk_envs.train.checkpoint import save_checkpoint
from msk_envs.train.nets.deterministic_policy import DeterministicPolicy
from msk_envs.train.nets.normalizers import RewardNormalizer
from msk_envs.train.off_policy import OffPolicyTrainer

from .config import TD3Config


class TD3Trainer(OffPolicyTrainer):
    """ FastTD3: deterministic actor with exploration noise, distributional twin critic """
    algo = "td3"

    def __init__(self, cfg: TD3Config, **kwargs):
        super().__init__(cfg, **kwargs)
        self.q_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.q_optimizer,
            T_max=cfg.num_learning_iterations,
            eta_min=cfg.critic_learning_rate_end,
        )
        self.actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.actor_optimizer,
            T_max=cfg.num_learning_iterations,
            eta_min=cfg.actor_learning_rate_end,
        )
        if cfg.reward_normalization:
            self.reward_normalizer = RewardNormalizer(
                gamma=cfg.gamma,
                device=self.device,
                g_max=min(abs(cfg.v_min), abs(cfg.v_max)),
            )
            self._update_reward_stats = self.reward_normalizer.update_stats
            if cfg.compile:
                self._update_reward_stats = torch.compile(self._update_reward_stats, backend=cfg.compile_backend)

    def _make_actor(self):
        cfg, device = self.cfg, self.device
        return DeterministicPolicy(
            n_obs=self.n_obs,
            n_act=self.n_act,
            num_envs=cfg.num_envs,
            hidden_dim=cfg.actor_hidden_dim,
            std_min=cfg.std_min,
            std_max=cfg.std_max,
            use_layer_norm=cfg.use_layer_norm,
            device=device,
        )

    def explore(self, norm_obs, dones):
        return self._explore(obs=norm_obs, dones=dones)

    def after_env_step(self, rewards, prev_dones):
        if self.cfg.reward_normalization:
            # Discounted-return estimate, restarted for worlds whose episode ended on the previous step
            if prev_dones is None:
                prev_dones = torch.zeros_like(rewards, dtype=torch.bool)
            self._update_reward_stats(rewards, prev_dones.float())

    def update_critic(self, data):
        cfg = self.cfg
        with self.amp():
            observations = data["observations"]
            next_observations = data["next"]["observations"]
            actions = data["actions"]
            rewards = data["next"]["rewards"]
            if cfg.reward_normalization:
                rewards = self.reward_normalizer(rewards)
            dones = data["next"]["dones"].bool()
            truncations = data["next"]["truncations"].bool()
            bootstrap = (truncations | ~dones).float()

            with torch.no_grad():
                clipped_noise = torch.randn_like(actions)
                clipped_noise = clipped_noise.mul(cfg.policy_noise).clamp(-cfg.noise_clip, cfg.noise_clip)
                next_state_actions = (self.actor(next_observations) + clipped_noise).clamp(
                    self.action_low, self.action_high)
                discount = cfg.gamma ** data["next"]["effective_n_steps"]

                qf1_next_target_projected, qf2_next_target_projected = self.qnet_target.projection(
                    next_observations,
                    next_state_actions,
                    rewards,
                    bootstrap,
                    discount,
                )
                qf1_next_target_value = self.qnet_target.get_value(qf1_next_target_projected)
                qf2_next_target_value = self.qnet_target.get_value(qf2_next_target_projected)
                if cfg.use_cdq:
                    qf_next_target_dist = torch.where(
                        qf1_next_target_value.unsqueeze(1) < qf2_next_target_value.unsqueeze(1),
                        qf1_next_target_projected,
                        qf2_next_target_projected,
                    )
                    qf1_next_target_dist = qf2_next_target_dist = qf_next_target_dist
                else:
                    qf1_next_target_dist, qf2_next_target_dist = qf1_next_target_projected, qf2_next_target_projected

            qf1, qf2 = self.qnet(observations, actions)
            qf1_loss = -torch.sum(qf1_next_target_dist * F.log_softmax(qf1, dim=1), dim=1).mean()
            qf2_loss = -torch.sum(qf2_next_target_dist * F.log_softmax(qf2, dim=1), dim=1).mean()
            qf_loss = qf1_loss + qf2_loss

        critic_grad_norm = self._optimizer_step(qf_loss, self.q_optimizer, self.qnet)

        return {
            "qf_loss": qf_loss.mean(),
            "qf_max": qf1_next_target_value.max(),
            "qf_min": qf1_next_target_value.min(),
            "critic_grad_norm": critic_grad_norm.mean(),
            "buffer_rewards": rewards.mean(),
        }

    def update_actor(self, data):
        with self.amp():
            ref_actions = self.actor(data["observations"])
            q_value = self.qnet.q_value(data["observations"], ref_actions, self.cfg.use_cdq)
            actor_loss = -q_value.mean()

        actor_grad_norm = self._optimizer_step(actor_loss, self.actor_optimizer, self.actor)
        return {
            "actor_loss": actor_loss.detach(),
            "actor_grad_norm": actor_grad_norm.detach(),
        }

    def on_step_end(self):
        self.actor_scheduler.step()
        self.q_scheduler.step()

    def save(self, path):
        state = self._checkpoint_state()
        if self.cfg.save_optimizer_state:
            state.update({
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "q_optimizer_state_dict": self.q_optimizer.state_dict(),
                "actor_scheduler_state_dict": self.actor_scheduler.state_dict(),
                "q_scheduler_state_dict": self.q_scheduler.state_dict(),
                "grad_scaler_state_dict": self.scaler.state_dict(),
            })
        save_checkpoint(path, self.global_step, self.cfg, state)

    def load_checkpoint(self, path):
        checkpoint = self._load_networks(path)
        # Optimizer and scheduler states are only saved with save_optimizer_state
        optional_states = {
            "actor_optimizer_state_dict": self.actor_optimizer,
            "q_optimizer_state_dict": self.q_optimizer,
            "actor_scheduler_state_dict": self.actor_scheduler,
            "q_scheduler_state_dict": self.q_scheduler,
            "grad_scaler_state_dict": self.scaler,
        }
        for key, target in optional_states.items():
            if key in checkpoint:
                target.load_state_dict(checkpoint[key])
        return checkpoint.get("global_step", 0)
