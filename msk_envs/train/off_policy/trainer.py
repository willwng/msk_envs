""" Training loop shared by the off-policy algorithms (TD3 and SAC) """
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import tqdm
import warp as wp
from loguru import logger
from torch.amp import GradScaler, autocast

from msk_envs.train.checkpoint import module_state
from msk_envs.train.common import clip_grad_norm, mark_step, raw_reward_means, soft_update
from msk_envs.train.evaluation import evaluate_policy, evaluation_rng
from msk_envs.train.logging import TensorAverageMeterDict, make_logging_helper
from msk_envs.train.nets.buffer import SimpleReplayBuffer
from msk_envs.train.nets.distributional_critic import DistributionalCritic
from msk_envs.train.nets.gaussian_policy import GaussianPolicy
from msk_envs.train.nets.normalizers import EmpiricalNormalization
from msk_envs.train.nets.optimizer import make_optimizer
from msk_envs.train.run_paths import RunPaths

from .config import OffPolicyConfig

if TYPE_CHECKING:
    from msk_envs.envs.base import MSKEnv


class OffPolicyTrainer:
    """ TD3 and SAC share the replay buffer, distributional critic and delayed actor updates. """

    algo: str
    include_final_step: bool = False
    """ Whether to also run step num_learning_iterations (so the last log/checkpoint lands exactly on it) """

    def __init__(self, cfg: OffPolicyConfig, envs: "MSKEnv", eval_envs: "MSKEnv", paths: RunPaths, device: torch.device):
        self.cfg = cfg
        self.envs = envs
        self.eval_envs = eval_envs
        self.paths = paths
        self.device = device

        self.amp_enabled = cfg.amp
        self.amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16

        self.logging_helper = make_logging_helper(paths, device, cfg.num_envs, cfg.num_learning_iterations)
        self.training_metrics = TensorAverageMeterDict()

        self.n_obs = envs.num_obs()
        self.n_act = envs.num_actions()
        self.action_low, self.action_high = envs.action_range
        self.scaler = GradScaler(enabled=self.amp_enabled and self.amp_dtype == torch.float16)
        self.obs_normalizer = EmpiricalNormalization(self.n_obs, device=device) if cfg.obs_normalization else nn.Identity()
        self.global_step = 0
        self.critic_updates = 0
        if cfg.policy_frequency < 1:
            raise ValueError("policy_frequency must be positive")
        self.actor_metrics = {
            "actor_loss": torch.tensor(0.0, device=device),
            "actor_grad_norm": torch.tensor(0.0, device=device),
        }
        self.rb = SimpleReplayBuffer(
            cfg.num_envs, cfg.buffer_size, self.n_obs, self.n_act, cfg.num_steps, cfg.gamma, device
        )

        self.actor = self._make_actor()
        critic_kwargs = dict(
            n_obs=self.n_obs,
            n_act=self.n_act,
            num_atoms=cfg.num_atoms,
            v_min=cfg.v_min,
            v_max=cfg.v_max,
            hidden_dim=cfg.critic_hidden_dim,
            use_layer_norm=cfg.use_layer_norm,
            num_q_networks=cfg.num_q_networks,
            device=device,
        )
        self.qnet = DistributionalCritic(**critic_kwargs)
        self.qnet_target = DistributionalCritic(**critic_kwargs)
        self.qnet_target.load_state_dict(self.qnet.state_dict())

        optimizer_kwargs = dict(betas=(0.9, 0.95), weight_decay=cfg.weight_decay, optimizer=cfg.optimizer)
        self.q_optimizer = make_optimizer(self.qnet, lr=cfg.critic_learning_rate, **optimizer_kwargs)
        self.actor_optimizer = make_optimizer(self.actor, lr=cfg.actor_learning_rate, **optimizer_kwargs)

        self._explore = self.actor.explore
        if cfg.compile:
            backend = getattr(cfg, "compile_backend", "inductor")
            self.update_critic = torch.compile(self.update_critic, mode=cfg.compile_mode, backend=backend)
            self.update_actor = torch.compile(self.update_actor, mode=cfg.compile_mode, backend=backend)
            self._explore = torch.compile(self._explore, backend=backend)

    def _make_actor(self) -> nn.Module:
        raise NotImplementedError

    def _optimizer_step(self, loss, optimizer, network):
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward(inputs=tuple(network.parameters()))
        self.scaler.unscale_(optimizer)
        grad_norm = clip_grad_norm(network.parameters(), self.cfg.max_grad_norm, self.device)
        self.scaler.step(optimizer)
        self.scaler.update()
        return grad_norm

    @contextmanager
    def amp(self):
        with autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp_enabled):
            yield

    @torch._dynamo.disable
    def normalize_obs(self, obs: torch.Tensor, update=True) -> torch.Tensor:
        if not isinstance(self.obs_normalizer, nn.Identity):
            return self.obs_normalizer(obs, update=update)
        return self.obs_normalizer(obs)

    # --- Hooks ---

    def explore(self, norm_obs: torch.Tensor, dones: torch.Tensor | None) -> torch.Tensor:
        """ Actions to collect experience with, from normalized observations """
        raise NotImplementedError

    def after_env_step(self, rewards: torch.Tensor, prev_dones: torch.Tensor | None) -> None:
        """ Called after each env step, with the dones of the previous step """

    def update_critic(self, data) -> dict:
        raise NotImplementedError

    def update_actor(self, data) -> dict:
        raise NotImplementedError

    def update_metrics(self) -> dict:
        """ Extra metrics logged after every update """
        return {}

    def on_step_end(self) -> None:
        """ Called after each env step, once global_step has been incremented """

    def save(self, path: str) -> None:
        raise NotImplementedError

    def load_checkpoint(self, path: str) -> int:
        """ Restore training state from [path] and return its global step """
        raise NotImplementedError

    def _checkpoint_state(self):
        return {
            "algo": self.algo,
            "actor_state_dict": module_state(self.actor),
            "obs_normalizer_state": module_state(self.obs_normalizer),
            "critic_updates": self.critic_updates,
            "qnet_state_dict": module_state(self.qnet),
            "qnet_target_state_dict": module_state(self.qnet_target),
        }

    def _load_networks(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.critic_updates = checkpoint.get("critic_updates", 0)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.obs_normalizer.load_state_dict(checkpoint["obs_normalizer_state"])
        self.qnet.load_state_dict(checkpoint["qnet_state_dict"])
        self.qnet_target.load_state_dict(checkpoint["qnet_target_state_dict"])
        return checkpoint

    def evaluate(self, *, record: bool = False) -> tuple[float, float]:
        def policy(obs):
            obs = self.normalize_obs(obs, update=False)
            if isinstance(self.actor, GaussianPolicy):
                return self.actor.explore(obs, deterministic=True)
            return self.actor(obs)

        with evaluation_rng(self.device, self.cfg.eval_seed):
            return evaluate_policy(self.eval_envs, policy, self.cfg, self.paths, self.global_step, self.device,
                                   self.logging_helper.writer, record=record)

    # --- Loop ---

    def _update(self) -> None:
        cfg = self.cfg
        batch_size = max(cfg.batch_size // cfg.num_envs, 1)
        with self.logging_helper.record_learn_time():
            for data in self.rb.batches(batch_size, cfg.num_updates, lambda x: self.normalize_obs(x, update=False)):
                critic_metrics = self.update_critic(data)
                self.critic_updates += 1
                if self.critic_updates % cfg.policy_frequency == 0:
                    # Delayed updates reuse these outputs across CUDA graph replays.
                    self.actor_metrics = {
                        key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                        for key, value in self.update_actor(data).items()
                    }

                self.training_metrics.add({**critic_metrics, **self.actor_metrics, **self.update_metrics()})
                soft_update(self.qnet, self.qnet_target, cfg.tau)

    def train(self) -> None:
        cfg, envs = self.cfg, self.envs
        if cfg.checkpoint_path:
            self.global_step = self.load_checkpoint(cfg.checkpoint_path)

        async_training = getattr(cfg, "async_training", False)
        if async_training:
            if self.device.type != "cuda" or not envs.cuda_graph:
                raise ValueError("Async training requires a CUDA environment with CUDA graphs enabled.")
            learner = torch.cuda.current_stream(self.device)
            simulation = torch.cuda.Stream(device=self.device)
            warp_simulation = wp.stream_from_torch(simulation)

        obs = envs.reset()
        if async_training:
            # Bolt produces into the back buffer while the front remains valid for replay.
            obs, back = obs.clone(), torch.empty_like(obs)
        dones = None
        pbar = tqdm.tqdm(total=cfg.num_learning_iterations, initial=self.global_step)
        while self.global_step < cfg.num_learning_iterations or (
                self.include_final_step and self.global_step == cfg.num_learning_iterations):
            mark_step()
            overlap = async_training and self.rb.ptr >= max(1, cfg.learning_starts)
            with self.logging_helper.record_collection_time():
                with torch.no_grad(), self.amp():
                    actions = self.explore(self.normalize_obs(obs), dones)

                if async_training:
                    envs.pre_sim_step(actions)
                    simulation.wait_stream(learner)
                    with wp.ScopedStream(warp_simulation):
                        envs.launch_sim_step(synchronize=False)
                else:
                    next_obs, rewards, terminated, truncations, info = envs.step(actions)

            if async_training:
                try:
                    if overlap:
                        self._update()
                    with (
                        self.logging_helper.record_collection_time(),
                        torch.cuda.stream(simulation),
                        wp.ScopedStream(warp_simulation),
                    ):
                        result, rewards, terminated, truncations, info = envs.post_sim_step()
                        next_obs = back.copy_(result)
                finally:
                    learner.wait_stream(simulation)

            with self.logging_helper.record_collection_time():
                self.rb.add(obs, actions, next_obs, rewards, terminated, truncations, info)
                self.after_env_step(rewards, dones)

                dones = (terminated + truncations).bool()
                self.logging_helper.update_episode_stats(rewards, dones)
                if async_training:
                    back = obs
                obs = next_obs

            # Wait until the replay buffer has collected enough transitions before learning
            if self.rb.ptr >= cfg.learning_starts:
                if not overlap:
                    self._update()
                step = self.global_step

                if step % cfg.logging_interval == 0:
                    loss_dict = self.training_metrics.get_metrics_and_clear()
                    loss_dict["env_rewards"] = rewards.mean().item()
                    extra_log_dicts = {
                        "raw_rewards": raw_reward_means(info),
                        "additional_metrics": envs.additional_metrics(),
                    }
                    self.logging_helper.post_epoch_logging(it=step, loss_dict=loss_dict,
                                                           extra_log_dicts=extra_log_dicts)

                if cfg.save_interval > 0 and step > 0 and step % cfg.save_interval == 0:
                    logger.info(f"Saving model at global step {step}")
                    self.save(self.paths.checkpoint(step))

                if step > 0 and cfg.eval_freq > 0 and step % cfg.eval_freq == 0:
                    self.evaluate()
                if step > 0 and cfg.record_freq > 0 and step % cfg.record_freq == 0:
                    self.evaluate(record=True)

            if self.global_step >= cfg.num_learning_iterations:
                break
            self.global_step += 1
            self.on_step_end()
            pbar.update(1)
