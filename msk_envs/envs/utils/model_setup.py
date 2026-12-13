import bolt
import torch
import warp as wp
from bolt import ModelLoadResult, Model
from bolt.types import CoordinateLimitForce

from msk_envs.envs.utils.contact_params import parse_contact_params


class ModelInitializer:
    @staticmethod
    def modify_ground_collider(
            load_result: ModelLoadResult,
            ground_rotation: torch.Tensor,
    ) -> None:
        for collider in load_result.colliders:
            if collider == bolt.GROUND_COLLIDER:
                collider.transform = wp.transform(wp.vec3(), wp.quat(ground_rotation))

    @staticmethod
    def modify_collider_params(
            load_result: ModelLoadResult,
            contact_params_path: str,
            use_specified_contact_params: bool,
    ) -> None:
        # Ensure all colliders/lookups are up to date before modifying properties
        bolt.update_colliders(load_result)

        # Set collider contact properties
        if use_specified_contact_params:
            contact_params = parse_contact_params(contact_params_path)
            for params in contact_params:
                if params.geom_name not in load_result.collider_id_lookup:
                    print(f"Warning: geometry '{params.geom_name}' not found in geom_id_lookup, skipping.")
                    continue
                geom_id = load_result.collider_id_lookup[params.geom_name]
                load_result.colliders[geom_id].stiffness = params.stiffness
                load_result.colliders[geom_id].dissipation = params.dissipation
                load_result.colliders[geom_id].priority = params.priority
                load_result.colliders[geom_id].friction[0] = params.static_friction
                load_result.colliders[geom_id].friction[1] = params.dynamic_friction
                load_result.colliders[geom_id].friction[2] = params.viscous_friction
                load_result.colliders[geom_id].transition_velocity = params.transition_velocity
        # Probably isn't necessary, but fine to do anyway
        bolt.update_colliders(load_result)

    @staticmethod
    def modify_muscle_activation_dynamics(
            m: Model,
            muscle_activation_dynamics,
            muscle_activation_time_const: float,
            muscle_deactivation_time_const: float,
            muscle_activation_dynamics_smoothing: float,
            muscle_min_activation: float,
            muscle_max_activation: float,
    ) -> None:
        bolt.set_activation_type(m, muscle_activation_dynamics)
        # Individual muscle properties
        for mm in bolt.muscle_metadata(m):
            # Activation dynamics
            mm.activation_time_const = muscle_activation_time_const
            mm.deactivation_time_const = muscle_deactivation_time_const
            mm.activation_dynamics_smoothing = muscle_activation_dynamics_smoothing
            mm.min_activation = muscle_min_activation
            mm.max_activation = muscle_max_activation

    @staticmethod
    def modify_muscle_contraction_dynamics(
            m: Model,
            muscle_contraction_dynamics,
            muscle_multiplier: float,
            muscle_fiber_damping: float,
            muscle_active_force_width_scale: float,
            muscle_v_max: float,
            ignore_short_elastic_tendons: bool,
            force_rigid_tendons: bool,
    ) -> None:
        bolt.set_contraction_type(m, muscle_contraction_dynamics)
        # Individual muscle properties
        for mm in bolt.muscle_metadata(m):
            # Muscle force multiplier
            mm.max_isometric_force *= muscle_multiplier
            # Contraction dynamics
            mm.fiber_damping = muscle_fiber_damping
            mm.active_force_width_scale = muscle_active_force_width_scale
            mm.v_max = muscle_v_max
            # Rigid tendon
            if ignore_short_elastic_tendons:
                mm.ignore_tendon_compliance = \
                    (mm.ignore_tendon_compliance or mm.tendon_slack_length < mm.optimal_fiber_length)
            if force_rigid_tendons:
                mm.ignore_tendon_compliance = True

    @staticmethod
    def modify_joints(
            m: Model,
            armature: float,
            use_linear_stop: bool,
            root_free: bool,
    ) -> None:
        # Armature/joint settings
        dof_start = 6 if root_free else 0
        bolt.armature(m)[dof_start:] = armature
        bolt.set_use_linear_stop(m, use_linear_stop)

    @staticmethod
    def modify_coordinate_limit_upper(
            m: Model,
            load_result: ModelLoadResult,
            upper_limits: dict[str, float],
    ) -> None:
        """ Set the upper limit (rad) of the CoordinateLimitForce of each coordinate name in [upper_limits] """
        qpos_ids = {load_result.qpos_id_lookup[name]: name for name in upper_limits}
        limit_forces = m.coordinate_limit_force.numpy()
        modified = set()
        for limit_force in limit_forces:
            name = qpos_ids.get(int(limit_force["qpos_adr"]))
            if name is not None:
                limit_force["qpos_range"][1] = upper_limits[name]
                modified.add(name)
        assert modified == set(upper_limits), f"No limit force on {sorted(set(upper_limits) - modified)}"
        # Copy in place, so anything already holding the array (e.g. a CUDA graph) sees the new limits
        m.coordinate_limit_force.assign(
            wp.array(limit_forces, dtype=CoordinateLimitForce, device=m.coordinate_limit_force.device))
        # Keep the reported joint limits (for analytics) in sync
        for name, upper in upper_limits.items():
            lower = load_result.limit_id_lookup[name][0]
            load_result.limit_id_lookup[name] = (lower, upper)

    @staticmethod
    def modify_physics(
            m: Model,
            gravity: float,
    ) -> None:
        # Physics
        bolt.set_gravity(m, wp.vec3(0.0, gravity, 0.0))

    @staticmethod
    def modify_integrator(
            m: Model,
            integrator_accuracy: float,
            integrator_min_step_size: float,
            integrator_use_inf_norm: bool,
            use_implicit_damping: bool,
            use_implicit_friction_damping: bool,
            use_linearly_implicit_fibers: bool,
            step_estimator: bolt.StepEstimator,
    ) -> None:
        bolt.set_integrator_accuracy(m, integrator_accuracy)
        bolt.set_integrator_min_step_size(m, integrator_min_step_size)
        bolt.set_integrator_use_inf_norm(m, integrator_use_inf_norm)

        bolt.set_implicit_damping(m, use_implicit_damping)
        bolt.set_implicit_friction_damping(m, use_implicit_friction_damping)
        bolt.set_linearly_implicit_fibers(m, use_linearly_implicit_fibers)

        bolt.set_step_estimator(m, step_estimator)

