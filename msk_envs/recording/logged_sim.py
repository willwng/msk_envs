""" A wrapper around an MSKEnv that records frames at a fixed rate, for animations and analytics """
import gzip
import json
import math
import os

import bolt
import torch
import warp as wp

from msk_envs.envs.base import MSKEnv
from .animation import create_animation_json
from .frame_data import WrapSurfaceData
from .frame_parser import parse_frame
from .muscle_paths import MusclePathSampler
from .pdf_report import create_pdf_output


class LoggedSim:
    """
    Steps [envs] like MSKEnv.step, recording a FrameData every [delta_t_log] seconds of sim time for each world
    (until that world's episode ends), along with the reward breakdown of each policy step.
    """

    TIME_EPS = 1e-6
    """ s: logging times this close to the current sim time count as reached (adaptive integrators), so no near-zero
    integration step is taken """

    def __init__(
            self,
            envs: MSKEnv,
            device: torch.device,
            delta_t_log: float = 0.01,  # default record at 100Hz
    ):
        self.envs = envs
        if not math.isfinite(delta_t_log) or delta_t_log <= self.TIME_EPS:
            raise ValueError("Recording interval must be finite and greater than TIME_EPS")
        self.delta_t_log = delta_t_log
        n_worlds = envs.num_worlds

        # Build storage for things to track
        max_env_steps = int(envs.max_episode_duration / envs.delta_t) + 1
        self.finished = torch.zeros((n_worlds,), dtype=torch.bool, device=device)
        self.rewards = torch.zeros((n_worlds, max_env_steps), dtype=torch.float32, device=device)
        self.episode_length = torch.zeros((n_worlds,), dtype=torch.int32, device=device)
        self.reward_data = [[] for _ in range(n_worlds)]
        self.max_env_steps = max_env_steps

        # Frame data: logged every delta_t_log seconds
        self.is_adaptive = self.envs.is_adaptive
        if not self.is_adaptive and self.delta_t_log < envs.delta_t_sim:
            raise ValueError("Recording FPS cannot exceed the fixed simulation step rate")
        self.frame_data = [[] for _ in range(n_worlds)]

        self.n_worlds = n_worlds
        self.curr_policy_step = 0
        self.curr_sim_step = 0
        self.frames_logged = 0
        self.device = device

        # Index to name lookups
        self.qpos_idx_to_name = {v: k for k, v in self.envs.qpos_id_lookup.items()}
        self.dof_idx_to_name = {v: k for k, v in self.envs.dof_id_lookup.items()}
        self.muscle_idx_to_name = {v: k for k, v in self.envs.muscle_id_lookup.items()}
        self.actuator_idx_to_name = {v: k for k, v in self.envs.actuator_id_lookup.items()}
        self.collider_idx_to_name = {v: k for k, v in self.envs.collider_id_lookup.items()}

        # Muscle polylines and wrapping surfaces for the viewers
        self.path_sampler = MusclePathSampler(self.envs)

        # Functions needed for analytics
        self.analytics_fn = [
            bolt.compute_muscle_passive_forces,
            bolt.compute_muscle_moments,
            bolt.compute_net_joint_moments,
            bolt.compute_muscle_force_breakdown,
        ]
        self.analytics_graph = self.envs.build_graph(*self.analytics_fn)

    def add_to_rl_log(self):
        # Track rewards
        ind_not_finished = torch.where(self.finished == 0)[0]
        if len(ind_not_finished) == 0:
            return
        # Total rewards, episode length
        rew = self.envs.get_rewards()
        self.rewards[ind_not_finished, self.curr_policy_step] = rew[ind_not_finished]
        self.episode_length[ind_not_finished] += 1

        # Reward breakdown
        reward_dict = {k: v.tolist() for k, v in self.envs.get_scaled_reward_dict().items()}
        finished = self.finished.tolist()
        for idx_world in range(self.n_worlds):
            if finished[idx_world]:
                continue
            self.reward_data[idx_world].append({k: float(v[idx_world]) for k, v in reward_dict.items()})

        self.curr_policy_step += 1

    def add_to_log(self):
        times = self.envs.time.tolist()
        finished = self.finished.tolist()
        if all(finished):
            return
        paths, wrap_transforms = self.path_sampler.sample()
        surfaces = self.path_sampler.wrap_surfaces

        for idx_world in range(self.n_worlds):
            if finished[idx_world]:
                continue
            wrap_surfaces = [
                WrapSurfaceData(name=s.name, wrap_type=s.wrap_type, size=s.size, half_length=s.half_length,
                                pos=wrap_transforms[idx_world, k, :3].tolist(),
                                rot=wrap_transforms[idx_world, k, 3:].tolist())
                for k, s in enumerate(surfaces)
            ]
            frame = parse_frame(
                m=self.envs.m,
                d=self.envs.d,
                body_name_to_idx=self.envs.body_id_lookup,
                qpos_idx_to_name=self.qpos_idx_to_name,
                dof_idx_to_name=self.dof_idx_to_name,
                limit_id_lookup=self.envs.limit_id_lookup,
                muscle_idx_to_name=self.muscle_idx_to_name,
                actuation_idx_to_name=self.actuator_idx_to_name,
                collider_idx_to_name=self.collider_idx_to_name,
                visual_load_results=self.envs.visuals,
                world_id=idx_world,
                frame_time=float(times[idx_world]),
                scene_settings=self.envs.scene_settings(idx_world),
                muscle_paths=[path[idx_world].tolist() for path in paths],
                wrap_surfaces=wrap_surfaces,
            )
            self.frame_data[idx_world].append(frame)

    def perform_post(self):
        """ Run post-processing and analytics task graphs """
        if self.envs.cuda_graph:
            wp.capture_launch(self.analytics_graph)
        else:
            for fn in self.analytics_fn:
                fn(self.envs.m, self.envs.d)
        wp.synchronize()

    def perform_step(self, dt: float, nstep: int, log: bool):
        # A captured training rollout always advances a whole control interval.
        # Recording can require shorter intervals to hit frame boundaries.
        if dt == self.envs.delta_t_sim and nstep == self.envs.sim_steps_per_env_step:
            self.envs.launch_sim_step(synchronize=False)
        else:
            bolt.rollout(self.envs.m, self.envs.d, dt=dt, nstep=nstep)
        if self.is_adaptive:
            bolt.check_integration(self.envs.d)
        if log:
            self.perform_post()
            self.add_to_log()

    def step(self, actions: torch.Tensor):
        if self.finished.all():
            return self.finished, None

        self.envs.pre_sim_step(actions)
        if self.is_adaptive:
            # All active worlds start at zero. Use integer frame and control indices
            # to avoid device clock reads and tiny steps at coincident boundaries.
            start = control_start = self.curr_policy_step * self.envs.delta_t
            end = (self.curr_policy_step + 1) * self.envs.delta_t
            target = (self.frames_logged + 1) * self.delta_t_log
            while target <= end + self.TIME_EPS:
                if abs(target - end) <= self.TIME_EPS:
                    target = end
                dt = self.envs.delta_t if target == end and start == control_start else target - start
                self.perform_step(dt, 1, log=True)
                self.frames_logged += 1
                start = target
                target = (self.frames_logged + 1) * self.delta_t_log
            if start < end:
                dt = self.envs.delta_t if start == control_start else end - start
                self.perform_step(dt, 1, log=False)
                self.perform_post()
        else:
            remaining = self.envs.sim_steps_per_env_step
            log = False
            while remaining:
                # Round absolute frame times to the nearest physics step to avoid cumulative drift.
                target = round((self.frames_logged + 1) * self.delta_t_log / self.envs.delta_t_sim)
                count = min(remaining, target - self.curr_sim_step)
                self.curr_sim_step += count
                log = self.curr_sim_step == target
                self.perform_step(self.envs.delta_t_sim, count, log=log)
                self.frames_logged += int(log)
                remaining -= count
            if not log:
                self.perform_post()

        # Now the policy step is done
        obs, rew, terminated, truncated, info = self.envs.rl_step()
        done = (terminated + truncated).bool()
        self.add_to_rl_log()  # Include the terminal transition.
        self.finished = self.finished | done
        return self.finished, obs

    def reset(self):
        self.curr_policy_step = 0
        self.curr_sim_step = 0
        self.frames_logged = 0
        self.finished[:] = 0
        self.rewards[:] = 0
        self.episode_length[:] = 0
        self.reward_data = [[] for _ in range(self.n_worlds)]
        self.frame_data = [[] for _ in range(self.n_worlds)]
        obs = self.envs.reset()

        self.add_to_log()
        return obs

    def get_rewards_mean(self):
        return self.rewards.sum(dim=1).float().mean()

    def get_episode_length_mean(self):
        return self.episode_length.float().mean()

    def _out_file(self, out_folder: str, base_filename: str, idx_world: int, ext: str) -> str:
        os.makedirs(out_folder, exist_ok=True)
        return os.path.join(out_folder, f"{base_filename}_{idx_world}{ext}")

    def save_frame_data(self, out_folder: str, base_filename: str, use_gzip: bool = False):
        """ Save the raw frame data into a JSON file for each world """
        for idx_world in range(self.n_worlds):
            frame_data = [frame.to_dict() for frame in self.frame_data[idx_world]]
            out_file = self._out_file(out_folder, base_filename, idx_world, ".json.gz" if use_gzip else ".json")
            with (gzip.open(out_file, "wt") if use_gzip else open(out_file, "w")) as f:
                json.dump(frame_data, f, indent=4)
            print("Saved frame data to", out_file)

    def save_animation(self, out_folder: str, base_filename: str, use_gzip: bool = False):
        """ Create the animation-ready JSON file for each world """
        for idx_world in range(self.n_worlds):
            out_file = self._out_file(out_folder, base_filename, idx_world, ".json.gz" if use_gzip else ".json")
            create_animation_json(self.frame_data[idx_world], out_file)
            print("Saved animation to", out_file)

    def save_analytics(self, out_folder: str, base_filename: str):
        """ Create PDF analytics files """
        for idx_world in range(self.n_worlds):
            out_file = self._out_file(out_folder, base_filename, idx_world, ".pdf")
            create_pdf_output(self.frame_data[idx_world], self.reward_data[idx_world], out_file)
            print("Saved analytics to", out_file)
