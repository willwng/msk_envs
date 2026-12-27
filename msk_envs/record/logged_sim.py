""" A wrapper around an MSKEnv that records frames at a fixed rate, for animations and analytics """
import gzip
import json
import math
import os
from contextlib import nullcontext

import bolt
import torch
import warp as wp
from bolt._src.torch_util import torch_scope
from tqdm import tqdm

from msk_envs.envs.base import MSKEnv

from .animation import create_animation
from .frame_parser import FrameParser
from .io import save_trajectory


class EpisodeStats:
    """ Track the first episode in each world, including the step that triggers auto-reset. """

    def __init__(self, num_worlds, device):
        self.finished = torch.zeros(num_worlds, dtype=torch.bool, device=device)
        self.returns = torch.zeros(num_worlds, device=device)
        self.lengths = torch.zeros(num_worlds, dtype=torch.long, device=device)

    def update(self, reward, terminated, truncated):
        active = ~self.finished
        self.returns += torch.where(active, reward, 0.0)
        self.lengths += active
        self.finished |= terminated.bool() | truncated.bool()
        return active

    def means(self):
        return torch.stack((self.returns.mean(), self.lengths.float().mean())).tolist()


class LoggedSim:
    """ Record the first episode of each world. Set analytics=False for dashboard animations only. """

    TIME_EPS = 1e-6
    """ s: logging times this close to the current sim time count as reached (adaptive integrators), so no near-zero
    integration step is taken """

    def __init__(
            self,
            envs: MSKEnv,
            device: torch.device,
            delta_t_log: float = 0.01,
            *,
            analytics: bool = True,
    ):
        self.envs = envs
        if not math.isfinite(delta_t_log) or delta_t_log <= self.TIME_EPS:
            raise ValueError("Recording interval must be finite and greater than TIME_EPS")
        self.delta_t_log = delta_t_log
        n_worlds = envs.num_worlds

        self.max_env_steps = math.ceil(envs.max_episode_duration / envs.delta_t)
        self.is_adaptive = envs.is_adaptive
        if not self.is_adaptive and delta_t_log < envs.delta_t_sim:
            raise ValueError("Recording FPS cannot exceed the fixed simulation step rate")
        self.n_worlds = n_worlds
        self.device = device
        self._clear()

        self.analytics = analytics
        self.parser = FrameParser(envs, analytics)
        self.analytics_fn = [
            bolt.compute_muscle_passive_forces,
            bolt.compute_muscle_moments,
            bolt.compute_net_joint_moments,
            bolt.compute_muscle_force_breakdown,
        ] if analytics else []
        self.analytics_graph = envs.build_graph(*self.analytics_fn) if analytics and envs.cuda_graph else None

    @property
    def finished(self):
        return self.stats.finished

    def add_to_rl_log(self, active, scaled_rewards):
        terms = {name: value.tolist() for name, value in scaled_rewards.items()}
        for i, valid in enumerate(active.tolist()):
            if valid:
                self.reward_data[i].append({name: values[i] for name, values in terms.items()})

    def add_to_log(self):
        for world, frame in self.parser.capture(self.finished.tolist()):
            self.frame_data[world].append(frame)

    def perform_post(self):
        """ Run post-processing and analytics task graphs """
        if self.analytics_graph is not None:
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
                wp.synchronize()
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
                wp.synchronize()

        obs, reward, terminated, truncated, info = self.envs.rl_step()
        active = self.stats.update(reward, terminated, truncated)
        self.curr_policy_step += 1
        if self.analytics:
            self.add_to_rl_log(active, info["scaled_rewards"])
        return self.finished, obs

    def _clear(self):
        self.curr_policy_step = 0
        self.curr_sim_step = 0
        self.frames_logged = 0
        self.stats = EpisodeStats(self.n_worlds, self.device)
        self.reward_data = [[] for _ in range(self.n_worlds)]
        self.frame_data = [[] for _ in range(self.n_worlds)]

    def reset(self):
        self._clear()
        obs = self.envs.reset()
        self.perform_post()
        self.add_to_log()
        return obs

    @torch.no_grad()
    def rollout(self, policy, progress: bool = False):
        with nullcontext() if self.envs.cuda_graph else torch_scope(self.device):
            obs = self.reset()
            for _ in tqdm(range(self.max_env_steps), disable=not progress):
                finished, obs = self.step(policy(obs))
                if finished.all():
                    break

    def get_rewards_mean(self):
        return self.stats.returns.mean()

    def get_episode_length_mean(self):
        return self.stats.lengths.float().mean()

    def _out_file(self, out_folder: str, base_filename: str, idx_world: int, ext: str) -> str:
        os.makedirs(out_folder, exist_ok=True)
        return os.path.join(out_folder, f"{base_filename}_{idx_world}{ext}")

    def save_frame_data(self, out_folder: str, base_filename: str, use_gzip: bool = False):
        """ Save the raw frame data into a JSON file for each world """
        if not self.analytics:
            raise ValueError("Frame data requires analytics=True")
        for idx_world, frames in enumerate(self.frame_data):
            out_file = self._out_file(out_folder, base_filename, idx_world, ".json.gz" if use_gzip else ".json")
            with (gzip.open(out_file, "wt") if use_gzip else open(out_file, "w")) as f:
                f.write("[")
                for i, frame in enumerate(frames):
                    if i:
                        f.write(",")
                    f.write(json.dumps(frame.to_dict(), separators=(",", ":")))
                f.write("]")
            print("Saved frame data to", out_file)

    def save_animation(self, out_folder: str, base_filename: str, use_gzip: bool = False):
        """ Create the animation-ready JSON file for each world """
        for idx_world in range(self.n_worlds):
            out_file = self._out_file(out_folder, base_filename, idx_world, ".json.gz" if use_gzip else ".json")
            save_trajectory(create_animation(self.frame_data[idx_world]), out_file)
            print("Saved animation to", out_file)

    def save_analytics(self, out_folder: str, base_filename: str):
        """ Create PDF analytics files """
        if not self.analytics:
            raise ValueError("PDF reports require analytics=True")
        from .pdf_report import create_pdf_output

        for idx_world in range(self.n_worlds):
            out_file = self._out_file(out_folder, base_filename, idx_world, ".pdf")
            create_pdf_output(self.frame_data[idx_world], self.reward_data[idx_world], out_file,
                              control_dt=self.envs.delta_t)
            print("Saved analytics to", out_file)
