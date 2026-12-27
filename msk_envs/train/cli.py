import torch
import warp as wp

from msk_envs.envs import make_env
from msk_envs.train.common import set_seed
from msk_envs.train.evaluation import evaluation_rng
from msk_envs.train.hyperparams import (
    BaseArgs,
    algo_config,
    get_args,
    pretty_print_base_args,
)
from msk_envs.train.logging import init_wandb_run
from msk_envs.train.ppo import PPOTrainer
from msk_envs.train.run_paths import RunPaths
from msk_envs.train.sac import SACTrainer
from msk_envs.train.sapo import SAPOTrainer
from msk_envs.train.td3 import TD3Trainer

# register RL training algorithms here
TRAINERS = {
    "td3": TD3Trainer,
    "sac": SACTrainer,
    "ppo": PPOTrainer,
    "sapo": SAPOTrainer,
}


def run(args: BaseArgs, device: torch.device) -> None:
    """ Build the training and eval envs, and train with the algo selected by args.algo """
    cfg = algo_config(args)

    # Training envs
    env_kwargs = dict(
        env_config=args.env_config,
        device=device,
        cuda_graph=device.type == "cuda" and args.algo != "sapo"
    )
    envs = make_env(num_envs=cfg.num_envs, requires_visuals=False, **env_kwargs)

    # Eval envs
    eval_envs = None
    if cfg.eval_freq > 0 or cfg.record_freq > 0:
        with evaluation_rng(device, cfg.eval_seed):
            eval_envs = make_env(num_envs=cfg.num_eval_envs, requires_visuals=cfg.record_freq > 0, **env_kwargs)

    # Start training
    paths = RunPaths(args.exp_name)
    trainer = TRAINERS[args.algo](cfg, envs=envs, eval_envs=eval_envs, paths=paths, device=device)
    paths.save_config(args, envs)
    trainer.train()


def main():
    args = get_args()
    set_seed(args.seed)
    pretty_print_base_args(args)

    assert torch.cuda.is_available(), "CUDA device not available"
    device = torch.device(f"cuda:{args.gpu_id}")
    torch.cuda.set_device(device)
    wp.set_device(str(device))

    init_wandb_run(args)
    run(args, device)
