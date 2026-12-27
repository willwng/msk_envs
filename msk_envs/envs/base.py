""" Base environment that other envs inherit. Handles bindings to Bolt """
import math
from contextlib import nullcontext

import bolt
import torch
import warp as wp
from bolt._src.torch_util import torch_scope

from msk_envs.envs.utils.model_setup import configure_model
from msk_envs.envs.utils.perturber import Perturber
from msk_envs.envs.utils.scene_settings import SceneSettings
from msk_envs.envs.utils.starting_state import StartingStateHelper
from msk_envs.geometry import (
    get_position_from_transform,
    get_rotation_from_transform,
    quat_normalize,
)

from .config import EnvConfig, resolve_model_path


class MSKEnv:
    def __init__(
            self,
            num_envs: int,
            env_config: EnvConfig,
            device: torch.device,
            requires_visuals: bool,
            cuda_graph: bool,
            debug: bool = False
    ):
        self.num_worlds = num_envs
        self.device = device
        self.debug = debug

        with nullcontext() if cuda_graph else torch_scope(device):
            self._load_model(env_config, requires_visuals)
            self._bind_state()

        self.obs_qpos_ids = slice(None)
        self.action_range = (-1.0, 1.0)
        self.max_episode_duration = env_config.max_episode_duration
        self.delta_t = env_config.delta_t
        self.reward_dict = {}
        self.reward_lambdas = env_config.reward_lambdas

        self.is_adaptive = bolt.is_adaptive(env_config.integrator)
        self.delta_t_sim = self.delta_t if self.is_adaptive else env_config.delta_t_sim
        self.sim_steps_per_env_step = 1 if self.is_adaptive else math.ceil(self.delta_t / self.delta_t_sim)
        self.cuda_graph = cuda_graph
        self.step_graph = self.build_graph(
            lambda m, d: bolt.rollout(m, d, dt=self.delta_t_sim, nstep=self.sim_steps_per_env_step)
        )
        self.fk_graph = self.build_graph(bolt.fk)
        self.reset_graph = self.build_graph(bolt.reset)

        self.perturber = Perturber(
            num_envs=num_envs,
            device=self.device,
            perturbation_duration=env_config.perturbation_duration,
            perturbation_frequency=env_config.perturbation_frequency,
            force_std=env_config.force_std,
            delta_t=self.delta_t,
            enabled=env_config.apply_perturbations,
        )

        self.starting_state_helper = StartingStateHelper(
            starting_pose_path=resolve_model_path(env_config.starting_pose_path),
            qpos_id_lookup=self.qpos_id_lookup,
            dof_id_lookup=self.dof_id_lookup,
            num_qpos=self.num_qpos,
            num_dofs=self.num_dofs,
            num_muscles=self.num_muscles,
            num_envs=num_envs,
            apply_start_noise=env_config.apply_start_noise,
            apply_swap_lr=env_config.apply_swap_lr,
            q_noise=env_config.q_noise,
            qv_noise=env_config.qv_noise,
            default_activation=env_config.default_activation,
            device=self.device,
        )
        self.enforce_ground_contact = env_config.enforce_ground_contact

    def _load_model(self, env_config: EnvConfig, requires_visuals: bool) -> None:
        model_path = resolve_model_path(env_config.model_path)
        muscle_path = resolve_model_path(
            env_config.muscle_function_path) if env_config.use_function_based_path else None
        self.load_result = bolt.load_model(
            model_path=model_path,
            n_worlds=self.num_worlds,
            integrator=env_config.integrator,
            requires_visuals=requires_visuals,
            muscle_fn_path=muscle_path,
            fused=env_config.fused_CUDA and self.device.type == "cuda",
        )
        self.geometry_model_spec = {"model_path": model_path, "scene": None, "integrator": env_config.integrator}
        self.m = self.load_result.model
        self.d = self.load_result.data
        self.root_free = self.load_result.root_free

        self._add_colliders(env_config)
        self.ground_rotation = quat_normalize(
            torch.tensor(env_config.ground_rotation, dtype=torch.float, device=self.device)
        )
        configure_model(self.load_result, env_config, self.ground_rotation)
        self._modify_model()
        bolt.reinitialize_model(self.m, self.d)

    def _bind_state(self) -> None:
        """ Store name lookups, model properties, and references to the simulator's state tensors """
        load_result = self.load_result
        self.body_id_lookup = load_result.body_id_lookup
        self.dof_id_lookup = load_result.dof_id_lookup
        self.qpos_id_lookup = load_result.qpos_id_lookup
        self.limit_id_lookup = load_result.limit_id_lookup
        self.muscle_id_lookup = load_result.muscle_id_lookup
        self.actuator_id_lookup = load_result.actuator_id_lookup
        self.collider_id_lookup = load_result.collider_id_lookup
        self.visuals = load_result.mesh_load_results
        self.ground_id = self.body_id_lookup["ground"]
        self.root_id = self.body_id_lookup["pelvis"]

        self.num_qpos = bolt.get_num_qpos(self.m)
        self.num_dofs = bolt.get_num_dofs(self.m)
        self.num_bodies = bolt.get_num_bodies(self.m)
        self.num_muscles = bolt.get_num_muscles(self.m)
        self.num_actuators = bolt.get_num_actuators(self.m)
        self.num_colliders = bolt.get_num_colliders(self.m)
        self.muscle_metadata = bolt.muscle_metadata(self.m)
        self.muscle_max_isometric_forces = bolt.muscle_max_isometric_forces(self.m)  # read-only
        self.body_mass = bolt.body_mass(self.m)
        self.total_mass = self.body_mass.sum()
        self.gravity = bolt.gravity(self.m)
        self.collider_sizes = bolt.get_collider_sizes(self.m)
        self.collider_body_id = bolt.geom_bodyid(self.m)

        self.time = bolt.time(self.d)

        self.muscle_activations = bolt.muscle_activations(self.d)
        self.muscle_excitations = bolt.muscle_excitations(self.d)
        self.muscle_norm_fiber_lengths = bolt.muscle_norm_fiber_lengths(self.d)  # in optimal fiber length (ofl)
        self.muscle_norm_fiber_velocities = bolt.muscle_norm_fiber_velocities(self.d)  # in ofl/s
        self.muscle_passive_length_multiplier = bolt.muscle_passive_length_multiplier(self.d)
        self.muscle_active_length_multiplier = bolt.muscle_active_length_multiplier(self.d)
        self.muscle_active_velocity_multiplier = bolt.muscle_active_velocity_multiplier(self.d)
        self.muscle_moment_arms = bolt.muscle_moment_arms(self.d)

        self.actuator_activations = bolt.actuator_activations(self.d)
        self.actuator_activations_dot = bolt.actuator_activations_dot(self.d)
        self.actuator_excitations = bolt.actuator_excitations(self.d)

        self.body_transforms = bolt.body_transforms(self.d)
        self.body_positions = bolt.body_com_positions(self.d)
        self.root_pos = self.body_positions[:, self.root_id]
        self.body_rotations = get_rotation_from_transform(self.body_transforms)
        self.body_velocities = bolt.body_velocities(self.d)
        self.body_accelerations = bolt.body_accelerations(self.d)
        self.body_user_forces = bolt.body_user_forces(self.d)
        self.body_lin_velocities = self.body_velocities[..., 3:]

        self.joint_positions = bolt.joint_positions(self.d)
        self.joint_velocities = bolt.joint_velocities(self.d)
        self.ufrc_spring = bolt.ufrc_spring(self.d)
        self.ufrc_damper = bolt.ufrc_damper(self.d)
        self.ufrc_limit = bolt.ufrc_limit(self.d)
        self.ufrc_muscle_passive = bolt.ufrc_muscle_passive(self.d)

        self.collider_forces = bolt.collider_forces(self.d)
        self.collider_positions = get_position_from_transform(bolt.get_collider_transforms(self.d))
        self.grf = bolt.grf(self.d)

        self.visual_transforms = bolt.get_visual_transforms(self.d)
        self.visual_positions = get_position_from_transform(self.visual_transforms)
        self.visual_rotations = get_rotation_from_transform(self.visual_transforms)
        self.site_positions = bolt.site_positions(self.d)
        self.marker_positions = self.site_positions[:, bolt.get_site_marker_slice(self.m), :]

    def build_graph(self, *fns):
        """ Returns the CUDA Graph for executing [fns] """
        if not self.cuda_graph:
            return None
        assert torch.cuda.is_available()
        with wp.ScopedCapture() as capture:
            for fn in fns:
                fn(self.m, self.d)
        return capture.graph

    def launch_sim_step(self, *, synchronize: bool = True) -> None:
        """Advance to the next control time. Async callers must wait before reading simulator state."""
        if self.cuda_graph:
            wp.capture_launch(self.step_graph)
        else:
            with torch_scope(self.device):
                bolt.rollout(self.m, self.d, dt=self.delta_t_sim, nstep=self.sim_steps_per_env_step)
        if synchronize:
            wp.synchronize()

    def fk(self):
        if self.cuda_graph:
            wp.capture_launch(self.fk_graph)
            wp.synchronize()
        else:
            with torch_scope(self.device):
                bolt.fk(self.m, self.d)

    def _add_colliders(self, env_config: EnvConfig) -> None:
        """ Add colliders to self.load_result.colliders. Runs before the model is (re)initialized """

    def _modify_model(self) -> None:
        """ Task-specific changes to self.m (e.g. joint limits). Runs after the config's model modifications """

    def _upon_reset_pre_sim(self, reset_mask: torch.Tensor) -> None:
        """ Additional reset behavior. Occurs before sim reset """

    def _upon_reset_post_sim(self, reset_mask: torch.Tensor) -> None:
        """ Additional reset behavior. Occurs after sim reset """

    def _pre_step(self) -> None:
        """ Any computations needed before the actions are applied """

    def update_metrics(self) -> None:
        """ Update additional metrics after each sim step """

    def additional_metrics(self) -> dict:
        """ Additional metrics to log during training """
        return {}

    def scene_settings(self, world_id: int = 0) -> SceneSettings:
        """ Scene settings for the viewer/renderer, in world [world_id] """
        return SceneSettings()

    def observe(self, q, v, activations, fiber_lengths, motors, *, prefix=(), suffix=()) -> torch.Tensor:
        """ Policy input from either the live simulator or a differentiable state. """
        return torch.cat((*prefix, activations, fiber_lengths, motors, q[:, self.obs_qpos_ids], v, *suffix), dim=1)

    def _get_obs(self) -> torch.Tensor:
        return self.observe(
            self.joint_positions, self.joint_velocities, self.muscle_activations,
            self.muscle_norm_fiber_lengths, self.actuator_activations
        ).detach()

    def _compute_raw_reward_dict(self) -> None:
        """ Compute self.reward_dict. Guaranteed to run once per step """
        raise NotImplementedError

    def _get_terminated(self) -> torch.Tensor:
        raise NotImplementedError

    def _qpos_ids_excluding(self, *qpos_names: str) -> torch.Tensor:
        """ Indices of all qpos except [qpos_names] (names missing from the model are ignored) """
        exclude = {self.qpos_id_lookup[name] for name in qpos_names if name in self.qpos_id_lookup}
        keep = [i for i in range(self.num_qpos) if i not in exclude]
        return torch.tensor(keep, device=self.device, dtype=torch.long)

    def num_obs(self) -> int:
        return self._get_obs().shape[1]

    def num_actions(self) -> int:
        return self.num_muscles + self.num_actuators

    def get_blank_actions(self) -> torch.Tensor:
        return self.muscle_excitations.new_zeros((self.num_worlds, self.num_actions()))

    def get_random_actions(self) -> torch.Tensor:
        actions = self.muscle_excitations.new_empty((self.num_worlds, self.num_actions()))
        return actions.uniform_(*self.action_range)

    @staticmethod
    def excitations(raw_action: torch.Tensor) -> torch.Tensor:
        return (torch.clamp(raw_action, -1.0, 1.0) + 1.0) / 2.0

    def _set_actions(self, raw_action) -> None:
        """ Actions are excitations of muscles then actuators, mapped from [-1, 1] to [0, 1] """
        excitations = self.excitations(raw_action)
        self.muscle_excitations.copy_(excitations[:, :self.num_muscles])
        self.actuator_excitations.copy_(excitations[:, self.num_muscles:])

    def scale_rewards(self, rewards: dict) -> dict:
        """ Scale rewards by their multiplier (defined in hyperparams) """
        return {
            key: self.reward_lambdas[key.replace("rew_", "lambda_")] * raw_value
            for key, raw_value in rewards.items()
        }

    def get_scaled_reward_dict(self) -> dict:
        return self.scale_rewards(self.reward_dict)

    def get_rewards(self) -> torch.Tensor:
        """ Return total rewards (after scaling) """
        return self._sum_rewards(self.get_scaled_reward_dict())

    def _sum_rewards(self, scaled_rewards: dict) -> torch.Tensor:
        total_rewards = torch.zeros(self.num_worlds, device=self.device)
        for value in scaled_rewards.values():
            total_rewards += value
        return total_rewards.detach()

    def _get_truncated(self):
        return (self.time.float() >= self.max_episode_duration).float()

    def _sample_starting_state(self, reset_mask: torch.Tensor) -> None:
        self.starting_state_helper.create_new_starting_poses(reset_mask=reset_mask)
        self._apply_starting_state(reset_mask)

        if self.enforce_ground_contact and self.root_free:
            self.fk()
            self.starting_state_helper.adjust_for_ground_contact(
                root_pos=self.root_pos,
                collider_sizes=self.collider_sizes,
                collider_body_id=self.collider_body_id,
                collider_positions=self.collider_positions,
                ground_rotation=self.ground_rotation,
                reset_mask=reset_mask,
                root_height_qpos_id=self.qpos_id_lookup["pelvis_ty"],
                ground_id=self.ground_id,
            )
            self._apply_starting_state(reset_mask)

    def _apply_starting_state(self, reset_mask: torch.Tensor) -> None:
        self.starting_state_helper.set_starting_state(
            time_out=self.time,
            q_out=self.joint_positions,
            qv_out=self.joint_velocities,
            activations_out=self.muscle_activations,
            actuator_activations_out=self.actuator_activations,
            reset_mask=reset_mask
        )

    def _perform_reset(self, reset_mask: torch.Tensor) -> None:
        self._upon_reset_pre_sim(reset_mask)
        self._sample_starting_state(reset_mask)
        bolt.set_reset(self.d, reset_mask)
        if self.cuda_graph:
            wp.capture_launch(self.reset_graph)
            wp.synchronize()
        else:
            with torch_scope(self.device):
                bolt.reset(self.m, self.d)
        self._upon_reset_post_sim(reset_mask)

    def pre_sim_step(self, actions) -> None:
        self._pre_step()
        self._set_actions(actions)
        if self.debug:
            assert not torch.isnan(actions).any(), "Actions contain NaN!"
        self.perturber.apply(self.root_id, self.body_user_forces)

    def rl_step(self):
        if self.debug and self.is_adaptive:
            bolt.check_integration(self.d)

        self._compute_raw_reward_dict()

        # Need obs *before* reset (for offline RL)
        final_obs = self._get_obs()
        scaled_rewards = self.get_scaled_reward_dict()
        rew = self._sum_rewards(scaled_rewards)
        terminated = self._get_terminated()
        truncated = self._get_truncated()
        done = terminated.bool() | truncated.bool()
        if done.any():
            self._perform_reset(done)

        # Need obs *after* reset and termination checks (e.g. carioca phase changes after termination check)
        obs = self._get_obs()

        if self.debug:
            assert not torch.isnan(final_obs).any(), "Observations contain NaN!"
            assert not torch.isnan(obs).any(), "Observations contain NaN!"
            assert not torch.isnan(rew).any(), "Rewards contain NaN!"

        info = {
            "final_observation": final_obs,
            "raw_rewards": self.reward_dict,
            "scaled_rewards": scaled_rewards,
        }
        return obs, rew, terminated, truncated, info

    def step(self, actions):
        self.pre_sim_step(actions)
        self.launch_sim_step()
        return self.post_sim_step()

    def post_sim_step(self):
        """Collect metrics, rewards and observations once Bolt has finished."""
        self.update_metrics()
        return self.rl_step()

    def reset(self):
        self._perform_reset(torch.ones(self.num_worlds, dtype=torch.bool, device=self.device))
        return self._get_obs()
