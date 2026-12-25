"""
Train a policy on a task env:

    python -m msk_envs.train.train <task> --algo <td3|sac|qflex|ppo|sapo> [options] env-config:<model> [env options]

See hyperparams.py for the tasks and their defaults.
"""
import torch
import warp as wp

from msk_envs.envs import make_env
from msk_envs.envs.config import DerivedEnv, EnvConfigSprinterExp
from msk_envs.train.sapo import SAPOTrainer
from msk_envs.train.common import RunPaths
from msk_envs.train.hyperparams import BaseArgs, algo_config, get_args, pretty_print_base_args
from msk_envs.train.ppo.evaluation import evaluation_rng
from msk_envs.train.ppo.trainer import PPOTrainer
from msk_envs.train.qflex.trainer import QFlexTrainer
from msk_envs.train.sac.trainer import SACTrainer
from msk_envs.train.td3.trainer import TD3Trainer
from msk_envs.train.utils import init_wandb_run, set_seed

TRAINERS = {
    "td3": TD3Trainer,
    "sac": SACTrainer,
    "qflex": QFlexTrainer,
    "ppo": PPOTrainer,
    "sapo": SAPOTrainer,
}


def run(args: BaseArgs, device: torch.device) -> None:
    """ Build the training and eval envs, and train with the algo selected by args.algo """
    cfg = algo_config(args)
    if args.algo == "sapo":
        if args.env_config.env_variant not in (DerivedEnv.SPRINT, DerivedEnv.IMITATION):
            raise ValueError("SAPO supports sprint and imitation")
        cfg.validate()
        if isinstance(args.env_config, EnvConfigSprinterExp):
            cfg.model = "sprinterexp"
    env_kwargs = dict(env_config=args.env_config, device=device, cuda_graph=device.type == "cuda" and args.algo != "sapo")
    envs = make_env(num_envs=cfg.num_envs, requires_visuals=False, **env_kwargs)
    if args.algo == "sapo":
        eval_envs = None
    elif args.algo == "ppo":
        eval_envs = None
        if cfg.eval_freq > 0 or cfg.record_freq > 0:
            with evaluation_rng(device, cfg.eval_seed):
                eval_envs = make_env(num_envs=cfg.num_eval_envs, requires_visuals=cfg.record_freq > 0, **env_kwargs)
    else:
        eval_envs = make_env(num_envs=cfg.num_eval_envs, requires_visuals=True, **env_kwargs)

    trainer = TRAINERS[args.algo](cfg, envs=envs, eval_envs=eval_envs, paths=RunPaths(args.exp_name), device=device)
    trainer.train()


def main():
    args = get_args()
    set_seed(args.seed)
    pretty_print_base_args(args)

    assert torch.cuda.is_available(), "CUDA device not available"
    device_str = f"cuda:{args.gpu_id}"
    wp.set_device(device_str)

    if args.use_wandb:
        init_wandb_run(args)
    device = torch.device(device_str)
    if args.algo == "sapo":
        with torch.cuda.device(device), wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device))):
            run(args, device)
    else:
        run(args, device)


if __name__ == "__main__":
    main()
