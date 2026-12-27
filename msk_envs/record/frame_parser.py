""" Read the active worlds once per recorded frame. """
import bolt

from .frame_data import (
    ActuatorData, AnimationFrame, AnimationMuscle, Arrow, BodyForces, ColliderData, FrameData, JointMoment,
    JointMuscleBreakdown, KineticData, MuscleData, NamedValue, VisualData, WrapSurfaceData,
)
from .muscle_paths import MusclePathSampler


def _names(lookup, count):
    by_id = {i: name for name, i in lookup.items()}
    return [by_id[i] for i in range(count)]


class FrameParser:
    def __init__(self, envs, analytics: bool):
        self.envs = envs
        self.analytics = analytics
        self.paths = MusclePathSampler(envs)
        self.mass = float(envs.total_mass)
        self.gravity = envs.gravity.y
        self.collider_names = _names(envs.collider_id_lookup, envs.num_colliders)
        self.collider_types = bolt.get_collider_types(envs.m).tolist()
        self.collider_sizes = envs.collider_sizes.tolist()
        self.muscle_names = _names(envs.muscle_id_lookup, envs.num_muscles)
        self.muscle_metadata = bolt.muscle_metadata_np(envs.m)
        if analytics:
            self.qpos_names = _names(envs.qpos_id_lookup, envs.num_qpos)
            self.dof_names = _names(envs.dof_id_lookup, envs.num_dofs)
            self.body_names = _names(envs.body_id_lookup, envs.num_bodies)
            self.actuator_names = _names(envs.actuator_id_lookup, envs.num_actuators)
            self.actuator_metadata = bolt.actuator_metadata_np(envs.m)

    def capture(self, finished):
        envs = self.envs
        times = envs.time.tolist()
        paths, transforms = self.paths.sample()
        lengths = bolt.muscle_length_info_np(envs.d)
        velocities = bolt.muscle_velocity_info_np(envs.d) if self.analytics else None
        for world, done in enumerate(finished):
            if done:
                continue
            wraps = [
                WrapSurfaceData(s.name, s.wrap_type, s.size, s.half_length, x[:3].tolist(), x[3:].tolist())
                for s, x in zip(self.paths.wrap_surfaces, transforms[world])
            ]
            muscles = self._muscles(world, paths, lengths, velocities)
            scene = self._scene(world)
            if self.analytics:
                frame = FrameData(time=times[world], muscles=muscles, wrap_surfaces=wraps, **scene, **self._details(world))
            else:
                frame = AnimationFrame(time=times[world], muscles=muscles, wrap_surfaces=wraps, **scene)
            yield world, frame

    def _scene(self, world):
        envs = self.envs
        visuals = envs.visual_transforms[world].tolist()
        colliders = bolt.get_collider_transforms(envs.d)[world].tolist()
        forces = envs.collider_forces[world].abs().tolist()
        external = envs.body_user_forces[world, 1:, 3:6].tolist()
        arrows = [Arrow(envs.body_transforms[world, i, :3].tolist(), force)
                  for i, force in enumerate(external, start=1) if any(force)]
        left = right = (0, 0, 0)
        if "talus_l" in envs.body_id_lookup and "talus_r" in envs.body_id_lookup:
            left = tuple(envs.body_positions[world, envs.body_id_lookup["talus_l"]].tolist())
            right = tuple(envs.body_positions[world, envs.body_id_lookup["talus_r"]].tolist())
        com = bolt.body_subtree_com_positions(envs.d)[world, 0].tolist()
        return dict(
            scene_settings=envs.scene_settings(world),
            visuals=[VisualData(mesh.file, x[:3], x[3:], mesh.scale) for mesh, x in zip(envs.visuals, visuals)],
            colliders=[ColliderData(self.collider_names[i], self.collider_types[i], x[:3], x[3:],
                                    self.collider_sizes[i], forces[i]) for i, x in enumerate(colliders)],
            kinetic_data=KineticData(tuple(com), left, right, tuple(envs.grf[world].tolist()), self.mass, self.gravity),
            arrows=arrows,
        )

    def _muscles(self, world, paths, lengths, velocities):
        envs = self.envs
        activation = envs.muscle_activations[world].tolist()
        excitation = envs.muscle_excitations[world].tolist()
        force = bolt.muscle_actuations(envs.d)[world].tolist()
        path_length = bolt.muscle_path_lengths(envs.d)[world].tolist()
        if self.analytics:
            path_velocity = bolt.muscle_path_velocities(envs.d)[world].tolist()
            arms = envs.muscle_moment_arms[world].tolist()

        muscles = []
        for i, name in enumerate(self.muscle_names):
            meta = self.muscle_metadata[i]
            length = lengths[world, i]
            data = dict(
                name=name, points=paths[i][world].tolist(),
                max_isometric_force=float(meta["max_isometric_force"]),
                optimal_fiber_length=float(meta["optimal_fiber_length"]),
                activation=activation[i], excitation=excitation[i], actuation=force[i], path_length=path_length[i],
                fiber_length=float(length["fiber_length"]), tendon_length=float(length["tendon_length"]),
            )
            if self.analytics:
                velocity = velocities[world, i]
                muscles.append(MuscleData(
                    **data,
                    tendon_slack_length=float(meta["tendon_slack_length"]),
                    pennation_angle=float(length["pennation_angle"]),
                    length_multiplier=float(length["fiber_active_force_length_multiplier"]),
                    passive_multiplier=float(length["fiber_passive_force_length_multiplier"]),
                    velocity_multiplier=float(velocity["fiber_force_velocity_multiplier"]),
                    damping_multiplier=float(velocity["fiber_damping_force_multiplier"]),
                    fiber_velocity=float(velocity["fiber_velocity"]),
                    path_velocity=path_velocity[i], moment_arm=arms[i],
                ))
            else:
                muscles.append(AnimationMuscle(**data))
        return muscles

    def _details(self, world):
        envs = self.envs
        d = envs.d
        qpos = envs.joint_positions[world].tolist()
        qvel = envs.joint_velocities[world].tolist()
        moments = [v[world].tolist() for v in (
            bolt.joint_moments(d), envs.ufrc_spring, envs.ufrc_damper, bolt.ufrc_muscle(d),
            envs.ufrc_muscle_passive, bolt.ufrc_actuator(d), envs.ufrc_limit,
        )]
        n = len(self.muscle_names)
        passive = bolt.qfrc_muscle_passive_breakdown(d)[world, :, :n].tolist()
        active = bolt.qfrc_muscle_active_breakdown(d)[world, :, :n].tolist()
        gravity = bolt.body_force_gravity(d)[world].tolist()
        contact = bolt.body_force_contact(d)[world].tolist()
        muscle = bolt.body_force_muscle(d)[world].tolist()
        activation = envs.actuator_activations[world].tolist()
        excitation = envs.actuator_excitations[world].tolist()
        return dict(
            joint_angles=[NamedValue(name, q, envs.limit_id_lookup[name]) for name, q in zip(self.qpos_names, qpos)],
            joint_velocities=[NamedValue(name, v) for name, v in zip(self.dof_names, qvel)],
            joint_moments=[JointMoment(name, *values) for name, *values in zip(self.dof_names, *moments)],
            joint_muscle_breakdown=[JointMuscleBreakdown(name, passive[i], active[i])
                                    for i, name in enumerate(self.qpos_names)],
            body_forces=[BodyForces(name, tuple(gravity[i]), tuple(contact[i]), tuple(muscle[i]))
                         for i, name in enumerate(self.body_names)],
            actuators=[ActuatorData(name, float(self.actuator_metadata["optimal_force"][i]), activation[i], excitation[i])
                       for i, name in enumerate(self.actuator_names)],
        )
