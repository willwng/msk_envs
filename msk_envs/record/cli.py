"""
Rollout one episode and save its animation, frame data and analytics PDF.
    python -m msk_envs.record [--checkpoint ckpt_path] [--out-dir out_dir] [--fps 100] \
        <task> env-config:<model> [env options]
Task arguments are the same as for training
"""
import argparse

import torch
import warp as wp

from msk_envs.envs import make_env
from msk_envs.train.hyperparams import get_args, pretty_print_base_args
from msk_envs.train.inference import load_policy

from .logged_sim import LoggedSim


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="", help="Policy checkpoint (random actions if not given)")
    parser.add_argument("--out-dir", default="rollouts")
    parser.add_argument("--fps", type=float, default=30.0, help="Recording rate")
    parser.add_argument("--animation-only", action="store_true", help="Skip frame data and PDF analytics")
    parser.add_argument("--deterministic", action="store_true",
                        help="Use the policy's mean action instead of sampling (SAC, SAPO, PPO)")
    cli, task_args = parser.parse_known_args()
    args = get_args(task_args)
    pretty_print_base_args(args)
    torch.manual_seed(args.seed)

    env_config = args.env_config
    env_config.q_noise = 0.0
    env_config.qv_noise = 0.0
    env_config.apply_swap_lr = False

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    wp.set_device(str(device))
    envs = make_env(num_envs=1, env_config=env_config, requires_visuals=True, cuda_graph=has_cuda, device=device)

    if cli.checkpoint:
        policy = load_policy(cli.checkpoint, deterministic=cli.deterministic).to(device)
    else:
        actions = envs.get_blank_actions()

        def policy(_obs):
            return torch.randn_like(actions)

    sim = LoggedSim(envs, device, delta_t_log=1.0 / cli.fps, analytics=not cli.animation_only)
    sim.rollout(policy, progress=True)
    mean_return, mean_length = sim.stats.means()
    print("Mean return:", mean_return)
    print("Mean episode length:", mean_length)

    sim.save_animation(cli.out_dir, "animation", use_gzip=True)
    if not cli.animation_only:
        sim.save_frame_data(cli.out_dir, "frame_data", use_gzip=True)
        sim.save_analytics(cli.out_dir, "analytics")
