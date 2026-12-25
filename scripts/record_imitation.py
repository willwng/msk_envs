"""Record deterministic imitation trials with muscle paths and muscle state for the dashboard."""

import argparse
from pathlib import Path

import numpy as np
import torch
import warp as wp

from msk_envs.envs import make_env
from msk_envs.envs.config import EnvConfigImitation
from msk_envs.recording.animation import create_animation_json
from msk_envs.recording.logged_sim import LoggedSim
from msk_envs.train.inference import load_policy


@torch.no_grad()
def record(env, path, out):
    policy = load_policy(str(path), deterministic=True).to(env.device)
    # Match the evaluation batch but record only the trial starting at frame zero.
    env.start_frames = torch.arange(env.num_worlds, device=env.device) * env.motion.last // env.num_worlds
    recorder = LoggedSim(env, env.device, delta_t_log=env.delta_t)
    recorder.finished[1:] = True
    # Restore the fresh simulator's default excitation before logging the initial pose.
    env._set_actions(env.get_blank_actions())
    obs = env.reset()
    recorder.perform_post()
    recorder.add_to_log()
    for _ in range(env.motion.last):
        done, obs = recorder.step(policy(obs))
        if done[0]:
            break
    frames = recorder.frame_data[0]
    create_animation_json(frames, str(out))
    print(out, len(frames), len(frames[0].muscles), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("dashboard/trajectories/imitation"))
    parser.add_argument("--generalist", action="store_true")
    parser.add_argument("--reference", default=EnvConfigImitation.reference)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wp.set_device("cuda:0")
    with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream())):
        with np.load(args.reference, allow_pickle=False) as motion:
            starts = len(motion["time"]) - 1
        env = make_env(
            EnvConfigImitation(
                reference=args.reference,
                generalist=args.generalist,
                default_activation=0.05 if args.generalist else 0.1,
            ),
            starts,
            torch.device("cuda:0"),
            True,
            False,
        )
        for path in args.checkpoints:
            record(env, path, args.out / f"{path.parent.name}_{path.stem}.json.gz")
