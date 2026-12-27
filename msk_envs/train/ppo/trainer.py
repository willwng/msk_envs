from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import tqdm
from loguru import logger

from msk_envs.train.checkpoint import cpu_state, module_state, save_checkpoint
from msk_envs.train.common import mark_step, raw_reward_means
from msk_envs.train.evaluation import evaluate_policy, evaluation_rng
from msk_envs.train.logging import TensorAverageMeterDict, make_logging_helper
from msk_envs.train.nets.normalizers import EmpiricalNormalization, RewardNormalizer
from msk_envs.train.nets.optimizer import make_optimizer
from msk_envs.train.nets.ppo_networks import PPOActor, PPOCritic
from msk_envs.train.run_paths import RunPaths

from .config import PPOConfig
from .rollout_storage import RolloutStorage

if TYPE_CHECKING:
    from msk_envs.envs.base import MSKEnv


class PPOTrainer:
    algo = "ppo"

    def __init__(self, cfg: PPOConfig, envs: "MSKEnv", eval_envs: "MSKEnv", paths: RunPaths, device: torch.device):
        self.cfg = cfg
        self.envs = envs
        self.eval_envs = eval_envs
        self.paths = paths
        self.device = device

        self.logging_helper = make_logging_helper(paths, device, cfg.num_envs, cfg.num_learning_iterations)
        self.training_metrics = TensorAverageMeterDict()

        n_obs, n_act = envs.num_obs(), envs.num_actions()
        action_bias = torch.zeros(n_act, device=device)
        action_bias[:envs.num_muscles] = cfg.init_action_bias
        network = dict(n_obs=n_obs, activation=cfg.activation, bf16=cfg.bf16,
                       use_layer_norm=cfg.use_layer_norm, device=device)
        self.actor = PPOActor(
            **network, n_act=n_act, hidden_dims=cfg.actor_hidden_dims, init_std=cfg.init_std,
            learnable_std=cfg.learnable_std, init_action_bias=action_bias,
        )
        self.critic = PPOCritic(**network, hidden_dims=cfg.critic_hidden_dims)

        optimizer_kwargs = dict(
            lr=cfg.learning_rate, betas=tuple(cfg.adam_betas), weight_decay=cfg.weight_decay,
            optimizer=cfg.optimizer, eps=cfg.adam_eps, fused=device.type == "cuda", muon_momentum=cfg.muon_momentum,
            muon_nesterov=cfg.muon_nesterov, muon_ns_steps=cfg.muon_ns_steps,
            muon_adjust_lr_fn=cfg.muon_adjust_lr_fn)
        self.actor_optimizer = make_optimizer(self.actor, **optimizer_kwargs)
        self.critic_optimizer = make_optimizer(self.critic, **optimizer_kwargs)
        self.lr = cfg.learning_rate

        self.obs_normalizer = nn.Identity()
        if cfg.obs_normalization:
            self.obs_normalizer = EmpiricalNormalization(n_obs, device, eps=cfg.obs_norm_eps)
        self.reward_normalizer = None
        if cfg.reward_normalization:
            self.reward_normalizer = RewardNormalizer(gamma=cfg.gamma, device=device, g_max=cfg.reward_norm_g_max)

        self.storage = RolloutStorage(cfg.num_envs, cfg.num_steps_per_env, n_obs, n_act, device)
        self.use_cuda_graph = (cfg.cuda_graph and device.type == "cuda"
                               and self.storage.num_steps * self.storage.num_envs % cfg.num_mini_batches == 0)
        self._reset_update_graph()
        self._compute_losses = self.compute_losses
        if cfg.compile:
            # Avoid nesting Inductor's reduce-overhead graphs inside the full update graph.
            mode = "default" if self.use_cuda_graph else cfg.compile_mode
            self._compute_losses = torch.compile(self.compute_losses, mode=mode, backend=cfg.compile_backend)
        self.global_step = 0

    def normalize(self, x, update):
        if isinstance(self.obs_normalizer, nn.Identity):
            return x
        x = self.obs_normalizer(x, update=update)
        if self.cfg.obs_norm_clip is not None:
            x = x.clamp(-self.cfg.obs_norm_clip, self.cfg.obs_norm_clip)
        return x

    def compute_losses(self, data):
        cfg = self.cfg
        log_probs, entropy, mu, sigma = self.actor.evaluate_actions(data["observations"], data["actions"])
        values = self.critic(data["observations"])

        # Clipped surrogate objective (advantages are normalized over the rollout)
        advantages = data["advantages"]
        ratio = torch.exp(log_probs - data["old_log_probs"])
        surrogate = ratio * advantages
        surrogate_clipped = torch.clamp(ratio, 1.0 - cfg.clip_param, 1.0 + cfg.clip_param) * advantages
        surrogate_loss = -torch.min(surrogate, surrogate_clipped).mean()

        # Clipped value loss
        old_values, returns = data["values"], data["returns"]
        value_clipped = old_values + (values - old_values).clamp(-cfg.value_clip_param, cfg.value_clip_param)
        value_loss = 0.5 * torch.max((values - returns).pow(2), (value_clipped - returns).pow(2)).mean()

        entropy = entropy.mean()
        actor_loss = surrogate_loss - cfg.entropy_coef * entropy
        critic_loss = cfg.value_loss_coef * value_loss

        # Closed-form KL between the rollout and current Gaussians, for logging and the adaptive schedule
        with torch.no_grad():
            old_mu, old_sigma = data["old_mu"], data["old_sigma"]
            kl = torch.sum(
                sigma.log() - old_sigma.log()
                + (old_sigma.pow(2) + (old_mu - mu).pow(2)) / (2.0 * sigma.pow(2))
                - 0.5,
                dim=-1,
            ).mean()
            clip_fraction = ((ratio - 1.0).abs() > cfg.clip_param).float().mean()
        return actor_loss, critic_loss, surrogate_loss, value_loss, entropy, kl, clip_fraction

    def _reset_update_graph(self):
        # Loading optimizer state replaces tensors referenced by any existing graph.
        self._update_graph = self._graph_batch = self._graph_metrics = None
        self._graph_lr = None
        self._warmup_steps = 0

    def update(self, data):
        """Update once. Consume the returned metrics before the next graph replay."""
        if not self.use_cuda_graph:
            return self._update(data)
        if self._graph_lr is None:
            # Install after checkpoint loading. A tensor LR lets the schedule change between replays.
            dtype = torch.float64 if self.cfg.optimizer == "muon" else torch.float32
            self._graph_lr = torch.tensor(self.lr, device=self.device, dtype=dtype)
            self._capture_stream = torch.cuda.Stream(device=self.device)
            for optimizer in (self.actor_optimizer, self.critic_optimizer):
                for group in optimizer.param_groups:
                    group["lr"] = self._graph_lr
                    if self.cfg.optimizer == "adamw":
                        group["capturable"] = True
        if self._warmup_steps < 3:
            # Real training minibatches initialize optimizer state and compiler caches exactly once.
            current = torch.cuda.current_stream(self.device)
            self._capture_stream.wait_stream(current)
            with torch.cuda.stream(self._capture_stream):
                metrics = self._update(data)
            current.wait_stream(self._capture_stream)
            self._warmup_steps += 1
            return metrics
        if self._update_graph is None:
            self._graph_batch = {k: torch.empty_like(v) for k, v in data.items()}
            self._update_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._update_graph, stream=self._capture_stream):
                self._graph_metrics = self._update(self._graph_batch)
        for key, value in data.items():
            self._graph_batch[key].copy_(value)
        self._update_graph.replay()
        return self._graph_metrics

    def _update(self, data):
        if self.cfg.compile:
            mark_step()
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        actor_loss, critic_loss, surrogate_loss, value_loss, entropy, kl, clip_fraction = self._compute_losses(data)
        (actor_loss + critic_loss).backward()
        max_norm = self.cfg.max_grad_norm if self.cfg.max_grad_norm > 0 else float("inf")
        actor_grad_norm = nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm)
        critic_grad_norm = nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm)
        self.actor_optimizer.step()
        self.critic_optimizer.step()

        return {
            "surrogate_loss": surrogate_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "kl": kl,
            "clip_fraction": clip_fraction,
            "actor_grad_norm": actor_grad_norm.detach(),
            "critic_grad_norm": critic_grad_norm.detach(),
        }

    def set_learning_rate(self, lr: float) -> None:
        self.lr = lr
        if self._graph_lr is not None:
            self._graph_lr.fill_(lr)
            return
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = lr

    def adapt_learning_rate(self, mean_kl: float) -> None:
        cfg = self.cfg
        if mean_kl > cfg.desired_kl * 2.0:
            self.set_learning_rate(max(cfg.min_learning_rate, self.lr / 1.5))
        elif 0.0 < mean_kl < cfg.desired_kl / 2.0:
            self.set_learning_rate(min(cfg.max_learning_rate, self.lr * 1.5))

    def evaluate(self, *, record: bool = False) -> tuple[float, float]:
        def policy(obs):
            return self.actor(self.normalize(obs, update=False))

        was_training = self.actor.training
        self.actor.eval()
        try:
            with evaluation_rng(self.device, self.cfg.eval_seed):
                return evaluate_policy(self.eval_envs, policy, self.cfg, self.paths, self.global_step, self.device,
                                       self.logging_helper.writer, record=record)
        finally:
            self.actor.train(was_training)

    def _optimizer_state(self, optimizer):
        # Keep graph-only parameters out of portable checkpoints.
        state = optimizer.state_dict()
        for group in state["param_groups"]:
            group["lr"] = self.lr
            if "capturable" in group:
                group["capturable"] = False
        if self.cfg.optimizer == "muon":
            for key, values in state["state"].items():
                if "step" in values:
                    state["state"][key] = dict(values, step=int(values["step"]))
        return state

    def save(self, path: str) -> None:
        state = {
            "algo": self.algo,
            "actor_state_dict": module_state(self.actor),
            "critic_state_dict": module_state(self.critic),
            "obs_normalizer_state": module_state(self.obs_normalizer),
            "actor_optimizer_state_dict": self._optimizer_state(self.actor_optimizer),
            "critic_optimizer_state_dict": self._optimizer_state(self.critic_optimizer),
        }
        if self.reward_normalizer is not None:
            state["reward_normalizer_state"] = cpu_state(self.reward_normalizer.stats_state_dict())
        save_checkpoint(path, self.global_step, self.cfg, state)

    def load_checkpoint(self, path: str) -> int:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.obs_normalizer.load_state_dict(checkpoint["obs_normalizer_state"])
        if "actor_optimizer_state_dict" in checkpoint:
            self._reset_update_graph()
            self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
            self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
            self.set_learning_rate(float(self.actor_optimizer.param_groups[0]["lr"]))
        else:  # saved with a single optimizer over the actor and critic
            logger.warning("Checkpoint has no per-network optimizer state; starting the optimizers fresh")
        if self.reward_normalizer is not None:
            if "reward_normalizer_state" in checkpoint:
                self.reward_normalizer.load_stats_state_dict(checkpoint["reward_normalizer_state"])
            else:  # saved before reward normalizer stats were checkpointed
                logger.warning("Checkpoint has no reward normalizer state; reward scaling restarts from scratch")
        return checkpoint.get("global_step", -1) + 1  # saved after the update

    @torch.no_grad()
    def collect_rollout(self, obs, prev_dones, log):
        cfg = self.cfg
        self.actor.eval()
        self.storage.clear()
        reward_sum = 0.0
        for _ in range(cfg.num_steps_per_env):
            x = self.normalize(obs, update=True)
            actions, log_probs, mu, sigma = self.actor.act(x)
            values = self.critic(x)
            obs, rewards, terminated, truncated, info = self.envs.step(actions)
            terminated, truncated = terminated.bool(), truncated.bool()
            dones = terminated | truncated

            train_rewards = rewards
            if self.reward_normalizer is not None:
                self.reward_normalizer.update_stats(rewards, prev_dones)
                prev_dones = dones.float()
                train_rewards = self.reward_normalizer(rewards)

            if cfg.bootstrap_truncations:
                timeouts = truncated & ~terminated
                if timeouts.any():
                    idx = timeouts.nonzero(as_tuple=True)[0]
                    final_obs = self.normalize(info["final_observation"][idx], update=False)
                    train_rewards = train_rewards.index_add(0, idx, cfg.gamma * self.critic(final_obs))

            self.storage.add(x, actions, train_rewards, dones, values, log_probs, mu, sigma)
            self.logging_helper.update_episode_stats(rewards, dones)
            if log:
                reward_sum += rewards.mean()

        last_values = self.critic(self.normalize(obs, update=False))
        self.storage.compute_returns(last_values, cfg.gamma, cfg.lam)
        raw_rewards = raw_reward_means(info) if log else None
        return obs, prev_dones, reward_sum, raw_rewards

    def learn(self):
        cfg = self.cfg
        self.actor.train()
        for data in self.storage.mini_batch_generator(cfg.num_mini_batches, cfg.num_learning_epochs):
            metrics = self.update(data)
            if cfg.schedule == "adaptive":
                self.adapt_learning_rate(metrics["kl"].item())
            self.training_metrics.add(metrics)

    def log_metrics(self, reward_sum, raw_rewards, lr):
        metrics = self.training_metrics.get_metrics_and_clear()
        metrics.update(
            env_rewards=(reward_sum / self.cfg.num_steps_per_env).item(),
            train_rewards=self.storage.rewards.mean().item(),
            learning_rate=lr,
            action_std=self.actor.log_std.exp().mean().item(),
        )
        self.logging_helper.post_epoch_logging(
            it=self.global_step, loss_dict=metrics,
            extra_log_dicts={"raw_rewards": raw_rewards, "additional_metrics": self.envs.additional_metrics()},
        )

    def train(self) -> None:
        cfg = self.cfg
        if cfg.checkpoint_path:
            self.global_step = self.load_checkpoint(cfg.checkpoint_path)

        obs = self.envs.reset()
        prev_dones = torch.zeros(self.envs.num_worlds, device=self.device)
        steps = range(self.global_step, cfg.num_learning_iterations)
        for step in tqdm.tqdm(steps, initial=self.global_step, total=cfg.num_learning_iterations):
            if cfg.schedule == "linear":
                fraction = 1.0 - step / cfg.num_learning_iterations
                self.set_learning_rate(cfg.learning_rate * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * fraction))

            log = step > 0 and step % cfg.logging_interval == 0
            lr = self.lr
            with self.logging_helper.record_collection_time():
                obs, prev_dones, reward_sum, raw_rewards = self.collect_rollout(obs, prev_dones, log)
            with self.logging_helper.record_learn_time():
                self.learn()

            if log:
                self.log_metrics(reward_sum, raw_rewards, lr)
            if step > 0 and cfg.save_interval > 0 and step % cfg.save_interval == 0:
                self.save(self.paths.checkpoint(step))
            if step > 0 and cfg.eval_freq > 0 and step % cfg.eval_freq == 0:
                self.evaluate()
            if step > 0 and cfg.record_freq > 0 and step % cfg.record_freq == 0:
                self.evaluate(record=True)
            self.global_step = step + 1
