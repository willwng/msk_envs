import bolt
import torch
import warp as wp

from msk_envs.envs.config import EnvConfig, resolve_model_path
from msk_envs.envs.utils.contact_params import parse_contact_params


def configure_colliders(result: bolt.ModelLoadResult, cfg: EnvConfig, ground_rotation: torch.Tensor) -> None:
    for collider in result.colliders:
        if collider == bolt.GROUND_COLLIDER:
            collider.transform = wp.transform(wp.vec3(), wp.quat(ground_rotation))

    if cfg.use_specified_contact_params:
        colliders = {collider.name: collider for collider in result.colliders}
        for params in parse_contact_params(resolve_model_path(cfg.contact_params_path)):
            collider = colliders.get(params.geom_name)
            if collider is None:
                print(f"Warning: geometry '{params.geom_name}' not found, skipping.")
                continue
            collider.stiffness = params.stiffness
            collider.dissipation = params.dissipation
            collider.priority = params.priority
            collider.friction[0] = params.static_friction
            collider.friction[1] = params.dynamic_friction
            collider.friction[2] = params.viscous_friction
            collider.transition_velocity = params.transition_velocity

    bolt.update_colliders(result)


def configure_muscles(m: bolt.Model, cfg: EnvConfig) -> None:
    bolt.set_activation_type(m, cfg.muscle_activation_dynamics)
    bolt.set_contraction_type(m, cfg.muscle_contraction_dynamics)
    for muscle in bolt.muscle_metadata(m):
        muscle.activation_time_const = cfg.muscle_activation_time_const
        muscle.deactivation_time_const = cfg.muscle_deactivation_time_const
        muscle.activation_dynamics_smoothing = cfg.muscle_activation_dynamics_smoothing
        muscle.min_activation = cfg.muscle_min_activation
        muscle.max_activation = cfg.muscle_max_activation
        muscle.max_isometric_force *= cfg.muscle_multiplier
        muscle.fiber_damping = cfg.muscle_fiber_damping
        muscle.active_force_width_scale = cfg.muscle_active_force_width_scale
        muscle.v_max = cfg.muscle_v_max
        if cfg.force_rigid_tendons or (
            cfg.ignore_short_elastic_tendons and muscle.tendon_slack_length < muscle.optimal_fiber_length
        ):
            muscle.ignore_tendon_compliance = True


def configure_model(result: bolt.ModelLoadResult, cfg: EnvConfig, ground_rotation: torch.Tensor) -> None:
    configure_colliders(result, cfg, ground_rotation)
    m = result.model
    configure_muscles(m, cfg)
    dof_start = 6 if result.root_free else 0
    bolt.armature(m)[dof_start:] = cfg.armature
    bolt.set_use_linear_stop(m, cfg.use_linear_stop)
    bolt.set_gravity(m, wp.vec3(0.0, cfg.gravity, 0.0))

    bolt.set_integrator_accuracy(m, cfg.integrator_accuracy)
    bolt.set_integrator_min_step_size(m, cfg.integrator_min_step_size)
    bolt.set_integrator_use_inf_norm(m, cfg.integrator_use_inf_norm)
    bolt.set_implicit_damping(m, cfg.use_implicit_damping)
    bolt.set_implicit_friction_damping(m, cfg.use_implicit_friction_damping)
    bolt.set_linearly_implicit_fibers(m, cfg.use_linearly_implicit_fibers)
    bolt.set_step_estimator(m, cfg.integrator_step_estimator)
