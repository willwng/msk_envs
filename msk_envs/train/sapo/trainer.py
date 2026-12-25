"""Short-horizon differentiable sprint trainers for Bolt."""

import copy
import math
from types import SimpleNamespace

import torch
from torch import nn
from torch.utils._pytree import tree_map

from msk_envs.train.nets.gaussian_policy import GaussianPolicy
from msk_envs.train.nets.normalizers import EmpiricalNormalization

from .config import SAPOConfig


class FrozenDamping:
    """Keep the implicit solve and contact wrench gradient, treating damping as constant."""

    def __init__(self, forces):
        self.forces = forces

    def evaluate(self, *args):
        force, update, damping = self.forces.evaluate(*args)
        if damping is None:
            raise ValueError("Detached damping requires implicit contact friction")
        # Fused Bolt explicitly requests a VJP for this output. Keep the edge with a zero seed.
        if damping.requires_grad:
            damping.register_hook(torch.zeros_like)
        return force, update, damping


def make_rollout(args):
    from msk_envs.envs.config import EnvConfigSprinter, EnvConfigSprinterExp
    from msk_envs.train.bptt import SprintRollout

    configs = {"sprinter": EnvConfigSprinter, "sprinterexp": EnvConfigSprinterExp}
    env_config = configs[getattr(args, "model", "sprinter")]()
    if getattr(args, "min_step", None) is not None:
        env_config.integrator_min_step_size = args.min_step
    minimum = args.transition_speed if args.contact == "smooth" else None
    rollout = SprintRollout.create(
        args.num_envs, torch.device("cuda:0"), args.control_hz, min_transition=minimum, env_config=env_config
    )
    if args.contact == "detach":
        contacts = rollout.sim.contacts
        contacts.forces = FrozenDamping(contacts.forces)
    return rollout


def td_lambda(rewards, next_values, done, gamma, lam):
    """Values are zero at true terminals and evaluated before reset at timeouts."""
    targets = torch.empty_like(rewards)
    tail = next_values[-1]
    for t in reversed(range(len(rewards))):
        boot = next_values[t]
        mixed = torch.where(done[t], boot, torch.lerp(boot, tail, lam))
        tail = rewards[t] + (gamma[t] if torch.is_tensor(gamma) and gamma.ndim else gamma) * mixed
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
    layers = []
    for width in widths:
        layers.append(nn.Linear(n_obs, width))
        norm = nn.LayerNorm(width)
        layers.extend((nn.SiLU(), norm) if norm_after_activation else (norm, nn.SiLU()))
        n_obs = width
    return nn.Sequential(*layers, nn.Linear(n_obs, 1))


def training_rollout(env, cfg):
    from msk_envs.envs.imitation import ImitationEnv
    from msk_envs.envs.lanes import SprintingEnv
    from msk_envs.train.bptt import ImitationRollout, SprintRollout

    if isinstance(env, ImitationEnv):
        if cfg.contact != "smooth" or cfg.transition_speed != 0.01:
            raise ValueError("Imitation uses smooth friction at 0.01 m/s")
        return ImitationRollout(env)
    if type(env) is not SprintingEnv:
        raise ValueError("SAPO requires sprint or imitation observations and rewards")
    speed = cfg.transition_speed if cfg.contact == "smooth" else None
    rollout = SprintRollout(env, min_transition=speed)
    if cfg.contact == "detach":
        contacts = rollout.sim.contacts
        contacts.forces = FrozenDamping(contacts.forces)
    return rollout


CRITIC_MODES = ("full", "kinematics", "detach-muscles", "velocity-only")


def critic_input(x, mode, n_kinematic, n_velocity, n_muscles):
    """Sprint observations end with observed joint positions followed by all joint velocities."""
    if mode == "full":
        return x
    if mode == "kinematics":
        return x[..., -n_kinematic:]
    if mode == "detach-muscles":
        split = 2 * n_muscles
    elif mode == "velocity-only":
        split = x.shape[-1] - n_velocity
    else:
        raise ValueError(f"Unknown critic mode {mode}")
    if not x.requires_grad:
        return x
    return torch.cat((x[..., :split].detach(), x[..., split:]), dim=-1)


class ShortHorizonTrainer:
    soft_survival = False
    actor_betas = (0.7, 0.95)
    actor_value_clip = None

    def __init__(self, cfg: SAPOConfig, envs=None, eval_envs=None, paths=None, device=None, *, rollout=None):
        cfg.validate()
        self.cfg = cfg
        self.paths = paths
        self.rollout = rollout if rollout is not None else training_rollout(envs, cfg)
        env = self.rollout.env
        self.envs = env
        self.device = env.device
        self.updates = 0
        self.critic_epochs = cfg.critic_epochs
        self.critic_batches = cfg.critic_batches
        self.actor_clip = cfg.actor_clip
        self.critic_mode = cfg.critic_mode
        self.critic_dim = env.num_obs()
        if self.critic_mode != "full":
            self.n_velocity = env.joint_velocities.shape[-1]
            self.n_kinematic = len(env.obs_qpos_ids) + self.n_velocity
            if self.critic_mode == "kinematics":
                if cfg.init_ppo_critic:
                    raise ValueError("Kinematics-only critics require a fresh value network")
                self.critic_dim = self.n_kinematic
        self.ppo_init = cfg.init_ppo
        self.value_scale = 1.0
        self.critics = None
        self.obs_clip = 10.0
        if self.ppo_init:
            self.load_ppo(env)
        else:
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
            self.actor_args = dict(num_envs=env.num_worlds, actor_hidden_dims=cfg.actor_hidden_dims, **options)
            self.actor = GaussianPolicy(
                env.num_obs(),
                env.num_actions(),
                env.num_worlds,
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
        self.ema = copy.deepcopy(self.actor).requires_grad_(False)
        if self.critics is None:
            self.critics = nn.ModuleList(
                [
                    critic(self.critic_dim, cfg.critic_hidden_dims, cfg.norm_after_activation)
                    for _ in range(self.num_critics)
                ]
            ).to(env.device)
        optimizer = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
        self.actor_opt = optimizer(self.actor.parameters(), lr=cfg.lr, betas=self.actor_betas)
        self.value_opt = optimizer(
            self.critics.parameters(),
            lr=cfg.critic_lr,
            betas=self.actor_betas if cfg.optimizer == "adamw" else (0.9, 0.999),
        )
        self.setup_objective(env)
        obs = env.reset()
        if not self.ppo_init:
            self.normalizer.update(obs)
        self.state = self.rollout.sim.state(env.d)

    def load_ppo(self, env):
        """Retain PPO's unsquashed Gaussian and freeze its observation statistics."""
        from msk_envs.train.inference import policy_from_checkpoint

        ck = torch.load(self.ppo_init, map_location="cpu", weights_only=True)
        policy = policy_from_checkpoint(ck, deterministic=True).to(env.device)
        if policy.algo != "ppo" or not isinstance(policy.obs_normalizer, EmpiricalNormalization):
            raise ValueError("Expected a PPO checkpoint with observation normalization")
        self.actor = policy.actor.train()
        if self.actor.actor[0].in_features != env.num_obs() or self.actor.log_std.numel() != env.num_actions():
            raise ValueError("PPO checkpoint does not match sprint observations or actions")
        self.normalizer = policy.obs_normalizer
        self.obs_clip = policy.obs_clip
        self.actor_args = {
            k: ck["args"][k]
            for k in ("actor_hidden_dims", "init_std", "learnable_std", "activation", "use_layer_norm", "bf16")
            if k in ck["args"]
        }
        self.actor_args["num_envs"] = env.num_worlds

        if self.cfg.init_ppo_critic:
            self.load_ppo_critic(env, ck)

    def load_ppo_critic(self, env, ck):
        from msk_envs.train.nets.normalizers import RewardNormalizer
        from msk_envs.train.nets.ppo_networks import PPOCritic

        cfg = ck["args"]
        if cfg["gamma"] != self.cfg.gamma:
            raise ValueError("PPO critic requires matching gamma")
        value = PPOCritic(
            env.num_obs(),
            cfg["critic_hidden_dims"],
            activation=cfg["activation"],
            use_layer_norm=cfg["use_layer_norm"],
            bf16=cfg.get("bf16", False),
        )
        value.load_state_dict(ck["critic_state_dict"])
        # Convert normalized PPO returns to the 100x native units of the actor objective.
        self.value_scale = 100.0
        if cfg["reward_normalization"]:
            norm = RewardNormalizer(cfg["gamma"], "cpu", g_max=cfg["reward_norm_g_max"])
            stats = dict(ck["reward_normalizer_state"])
            # Older PPO checkpoints nested the return moments under G_rms.
            if "G_rms" in stats:
                stats.update({f"G_rms.{k}": v for k, v in stats.pop("G_rms").items()})
            norm.load_stats_state_dict(stats)
            self.value_scale /= norm(torch.ones(1)).item()
        self.critics = nn.ModuleList([copy.deepcopy(value.critic) for _ in range(self.num_critics)]).to(env.device)

    def sample_action(self, x):
        if self.ppo_init:
            dist = self.actor.distribution(x)
            action = dist.rsample()
            # Only the simulator branch should pass through the action clipping hook.
            # Clipping the sample inside log_prob breaks cancellation of the mean derivative.
            return action.clone(), dist.log_prob(action).sum(-1)
        return self.actor.get_actions_and_log_probs(x)

    def normalize(self, obs):
        # EmpiricalNormalization.forward is no_grad. Keep the observation derivative.
        x = (obs - self.normalizer.mean) / (self.normalizer.std + self.normalizer.eps)
        return x if self.obs_clip is None else x.clamp(-self.obs_clip, self.obs_clip)

    def critic_obs(self, x):
        if self.critic_mode == "full":
            return x
        return critic_input(x, self.critic_mode, self.n_kinematic, self.n_velocity, self.rollout.env.num_muscles)

    def reset_done(self, state, done):
        env = self.rollout.env
        with torch.no_grad():
            env._perform_reset(done.float()[:, None])
            fresh = self.rollout.sim.state(env.d)
        return reset_rows(state, fresh, done)

    def window(self, stats):
        cfg = self.cfg
        state = self.state
        obs = self.rollout.observe(state)
        discount = obs.new_ones(obs.shape[0])
        objective = obs.new_zeros(obs.shape[0])
        batch = []
        discounts = []
        bootstrap = self.bootstrap_critics()
        bootstrap.requires_grad_(False)
        for t in range(cfg.horizon):
            x = self.normalize(obs)
            action, log_prob = self.sample_action(x)
            action.register_hook(lambda grad: clip_actions(grad, stats))
            if self.soft_survival:
                state, reward, terminated, timeout, survival = self.rollout.advance(
                    state, action, with_survival=True
                )
                continuation = cfg.gamma * survival
                discounts.append(continuation.detach())
            else:
                state, reward, terminated, timeout = self.rollout.advance(state, action)
                continuation = cfg.gamma
            done = terminated | timeout
            final_obs = self.rollout.observe(state)
            # Differentiable terminal value, with frozen critic parameters.
            z = self.critic_obs(self.normalize(final_obs))
            values = torch.cat([net(z) for net in bootstrap], dim=-1) * self.value_scale
            values = values.masked_fill(terminated[:, None], 0.0)
            entropy = -log_prob
            soft = self.training_reward(reward, entropy)
            end = done | (t + 1 == cfg.horizon)
            objective = objective + discount * (soft + continuation * end * values.mean(-1))
            discount = torch.where(done, 1.0, discount * continuation)
            batch.append(
                (
                    obs.detach(),
                    x.detach(),
                    soft.detach(),
                    values.detach().amin(-1),
                    done,
                    entropy.detach(),
                    reward.detach(),
                )
            )
            obs = final_obs
            if done.any():
                state = self.reset_done(state, done)
                obs = self.rollout.observe(state)
        self.state = tree_map(torch.Tensor.detach, state)
        data = [torch.stack(items) for items in zip(*batch)]
        if discounts:
            data.append(torch.stack(discounts))
        return -objective.mean() / cfg.horizon, data

    def update(self):
        stats = []
        self.actor_opt.zero_grad(set_to_none=True)
        loss, batch = self.window(stats)
        raw, x, soft, next_values, done, entropy, reward = batch[:7]
        gamma = batch[7] if self.soft_survival else self.cfg.gamma
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.actor.parameters(), self.actor_clip, error_if_nonfinite=True)
        if self.actor_value_clip is not None:
            nn.utils.clip_grad_value_(self.actor.parameters(), self.actor_value_clip)
        if self.cfg.decay_updates:
            fraction = min(1.0, self.updates / self.cfg.decay_updates)
            for opt, lr in ((self.actor_opt, self.cfg.lr), (self.value_opt, self.cfg.critic_lr)):
                opt.param_groups[0]["lr"] = lr + (self.cfg.final_lr - lr) * fraction
        self.actor_opt.step()
        self.updates += 1
        with torch.no_grad():
            for shadow, param in zip(self.ema.parameters(), self.actor.parameters()):
                shadow.lerp_(
                    param,
                    self.cfg.ema_rate if self.cfg.ema_rate is not None else max(0.001, 9 / (10 + self.updates)),
                )
            if not self.ppo_init:
                self.normalizer.update(raw.flatten(0, 1))

        self.critics.requires_grad_(True)
        targets = td_lambda(soft, next_values, done, gamma, self.cfg.lam) / self.value_scale
        value_loss = self.fit_critics(self.critic_obs(x), targets)

        alpha = self.finish_update(entropy)
        med, peak, clipped, invalid = torch.stack(stats).unbind(1)
        return {
            "reward": reward.mean(),
            "resets": done.sum(),
            "actor_loss": loss.detach(),
            "critic_loss": value_loss.detach(),
            "alpha": alpha,
            "entropy": entropy.mean(),
            "grad": norm,
            "action_median": med.median(),
            "action_max": peak.max(),
            "clipped": clipped.mean(),
            "invalid": invalid.sum(),
        }

    def fit_critics(self, x, targets):
        # Targets remain fixed across all epochs, including after critic updates.
        if self.critic_batches > 1:
            x = x.flatten(0, 1)
            targets = targets.flatten()
        for _ in range(self.critic_epochs):
            if self.critic_batches == 1:
                batches = [slice(None)]
            else:
                indices = torch.randperm(len(x), device=x.device)
                batches = indices.chunk(self.critic_batches)
            for idx in batches:
                inputs = x[idx]
                pred = torch.cat([net(inputs) for net in self.critics], dim=-1)
                value_loss = (pred - targets[idx].unsqueeze(-1)).square().mean()
                self.value_opt.zero_grad(set_to_none=True)
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critics.parameters(), self.cfg.critic_clip, error_if_nonfinite=True)
                self.value_opt.step()
        return value_loss.detach()

    def train(self, report=None):
        from msk_envs.train.common import make_logging_helper, save_checkpoint

        cfg = self.cfg
        log = None
        if self.paths is not None:
            log = make_logging_helper(
                self.paths, self.device, cfg.num_envs, cfg.horizon, cfg.num_learning_iterations
            )
        try:
            for step in range(1, cfg.num_learning_iterations + 1):
                for attempt in range(cfg.integration_retries + 1):
                    try:
                        metrics = self.update()
                        break
                    except RuntimeError as exc:
                        if (
                            not str(exc).startswith("Adaptive integration failed")
                            or attempt == cfg.integration_retries
                        ):
                            raise
                        print(f"retry={step} {exc}", flush=True)
                        self.actor_opt.zero_grad(set_to_none=True)
                        self.envs.reset()
                        self.state = self.rollout.sim.state(self.envs.d)
                if step == 1 or step % cfg.logging_interval == 0:
                    print(f"update={step}", *(f"{k}={v.item():.6g}" for k, v in metrics.items()), flush=True)
                    if log:
                        for k, v in metrics.items():
                            log.writer.add_scalar(f"Train/{k}", v.item(), step)
                if report:
                    report(step)
                if self.paths and (step % cfg.save_interval == 0 or step == cfg.num_learning_iterations):
                    state = self.checkpoint()
                    metadata = SimpleNamespace(**{**vars(cfg), **state.pop("args")})
                    save_checkpoint(self.paths.checkpoint(step), step, metadata, state)
        finally:
            if log:
                log.writer.close()

    def checkpoint(self):
        return {
            "algo": self.algo,
            "actor_state_dict": self.ema.state_dict(),
            "obs_normalizer_state": self.normalizer.state_dict(),
            "args": dict(
                self.actor_args,
                critic_mode=self.critic_mode,
                actor_clip=self.actor_clip,
                obs_norm_clip=self.obs_clip,
                obs_norm_eps=self.normalizer.eps,
                control_hz=round(1 / self.envs.delta_t),
                model=self.cfg.model,
                contact=self.cfg.contact,
                transition_speed=self.cfg.transition_speed,
            ),
        }


class SAPOTrainer(ShortHorizonTrainer):
    algo = "sapo"
    num_critics = 2

    def setup_objective(self, env):
        self.log_alpha = nn.Parameter(torch.tensor(math.log(self.cfg.initial_alpha), device=env.device))
        self.target_entropy = self.cfg.entropy_per_action * env.num_actions()
        optimizer = torch.optim.AdamW if self.cfg.optimizer == "adamw" else torch.optim.Adam
        self.alpha_opt = optimizer([self.log_alpha], lr=self.cfg.alpha_lr, betas=(0.7, 0.95))

    def bootstrap_critics(self):
        return self.critics

    def training_reward(self, reward, entropy):
        bonus = (entropy - self.target_entropy) / (2 * abs(self.target_entropy))
        return reward * 100 + self.log_alpha.detach().exp() * bonus

    def finish_update(self, entropy):
        self.alpha_opt.zero_grad(set_to_none=True)
        (self.log_alpha.exp() * (entropy.mean() - self.target_entropy)).backward()
        nn.utils.clip_grad_norm_([self.log_alpha], 0.5, error_if_nonfinite=True)
        self.alpha_opt.step()
        return self.log_alpha.detach().exp()


class SHAC(ShortHorizonTrainer):
    algo = "shac"
    num_critics = 1

    def setup_objective(self, env):
        self.target = copy.deepcopy(self.critics).requires_grad_(False)

    def bootstrap_critics(self):
        return self.target

    def training_reward(self, reward, entropy):
        return reward * 100

    @torch.no_grad()
    def finish_update(self, entropy):
        # DiffRL SHAC retains 40% of the preceding target after each epoch.
        for target, param in zip(self.target.parameters(), self.critics.parameters()):
            target.lerp_(param, 0.6)
        return entropy.new_zeros(())


class AnalyticalActorCritic(ShortHorizonTrainer):
    """SuperMimic-inspired survival-weighted objective through Bolt's physical dynamics."""

    algo = "analytic"
    num_critics = 1

    def __init__(self, cfg, **kwargs):
        from dataclasses import replace

        super().__init__(replace(cfg, critic_hidden_dims=(256, 128), critic_epochs=5, critic_batches=4), **kwargs)

    soft_survival = True
    actor_betas = (0.9, 0.95)
    actor_value_clip = 0.1

    def setup_objective(self, env):
        pass

    def bootstrap_critics(self):
        return self.critics

    def training_reward(self, reward, entropy):
        return reward * 100

    def finish_update(self, entropy):
        return entropy.new_zeros(())


TRAINERS = {cls.algo: cls for cls in (SAPOTrainer, SHAC, AnalyticalActorCritic)}


@torch.no_grad()
def evaluate(env, policy, hz, seed):
    """Evaluate only the first episode per world, including its terminal reward."""
    torch.manual_seed(seed)
    obs = env.reset()
    active = torch.ones(env.num_worlds, device=env.device, dtype=torch.bool)
    total = obs.new_zeros(env.num_worlds)
    duration = torch.zeros_like(total)
    distance = torch.zeros_like(total)
    for step in range(1, round(env.max_episode_duration * hz) + 1):
        obs, reward, terminated, truncated, info = env.step(policy(obs))
        total += torch.where(active, reward, 0.0)
        duration += active
        distance += torch.where(active, info["raw_rewards"]["rew_vel"], 0.0) / hz
        active &= ~(terminated.bool() | truncated.bool())
        if step == hz:
            survivors = active.sum().item()
        if not active.any():
            break
    return {
        "native_return": total.mean().item() * 30 / hz,
        "seconds": duration.mean().item() / hz,
        "distance_m": distance.mean().item(),
        "active_1s": survivors if step >= hz else 0,
    }
