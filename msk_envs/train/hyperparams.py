"""
Training CLI configs: one subcommand per task, which sets the task's env overrides and reward weights (lambda_*
fields), plus the config of every algo (the one used is chosen with --algo).
"""
import sys
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal, Union

import tyro

from msk_envs.envs.config import (
    DerivedEnv,
    EnvConfigImitation,
    EnvConfigSprinter,
    EnvConfigUnion,
)
from msk_envs.train.common import print_config
from msk_envs.train.ppo.config import PPOConfig
from msk_envs.train.run_paths import find_latest_checkpoint
from msk_envs.train.sac.config import SACConfig
from msk_envs.train.sapo.config import SAPOConfig
from msk_envs.train.td3.config import TD3Config

_env_options = ContextVar("env_options", default=frozenset())


@dataclass
class BaseArgs:
    algo: Literal["td3", "sac", "ppo", "sapo"] = "td3"
    project: str = "msk_sprinter"
    exp_prefix: str = ""
    exp_name: str = ""
    disable_wandb: bool = False
    resume: bool = False
    override_wandb_config: bool = False
    seed: int = 1
    gpu_id: int = 0

    env_config: EnvConfigUnion = field(default_factory=EnvConfigSprinter)
    td3_config: TD3Config = field(default_factory=TD3Config)
    sac_config: SACConfig = field(default_factory=SACConfig)
    ppo_config: PPOConfig = field(default_factory=PPOConfig)
    sapo_config: SAPOConfig = field(default_factory=SAPOConfig)

    pose_name = None
    env_variant = None
    env_defaults = {}

    def _apply_env_overrides(self):
        """ Apply task defaults unless the user supplied the corresponding environment option """
        if self.env_variant is None:
            return
        folder = Path(self.env_config.model_path).parent
        overrides = dict(
            env_variant=self.env_variant,
            starting_pose_path=str(folder / "poses" / self.pose_name),
            **self.env_defaults,
        )
        options = _env_options.get()
        for name, value in overrides.items():
            if not hasattr(self.env_config, name):
                raise ValueError(f"Unknown environment option {name}")
            option = name.replace("_", "-")
            if f"--env-config.{option}" not in options and f"--env-config.no-{option}" not in options:
                setattr(self.env_config, name, value)

    def __post_init__(self):
        self._apply_env_overrides()
        if self.resume and self.algo == "sapo":
            raise ValueError("SAPO checkpoints support inference only")
        if self.resume and (self.exp_name or self.exp_prefix):
            name = self.exp_name or self.exp_prefix
            checkpoint_path, found_exp_name, global_step = find_latest_checkpoint(name, exact=bool(self.exp_name))
            if checkpoint_path:
                self.exp_name = found_exp_name
                algo_config(self).checkpoint_path = checkpoint_path
                print(f"Resuming training from checkpoint: {checkpoint_path} at global_step={global_step}")
            else:
                print(f"No checkpoint found for '{name}'. Starting new training.")

        if self.algo == "td3":
            self.td3_config.save_optimizer_state = self.resume

        if not self.exp_name:
            date_name: str = datetime.now().strftime("%Y-%m-%d_%H-%M")
            self.exp_name = f"{self.exp_prefix}_{date_name}" if self.exp_prefix else date_name

        self.env_config.reward_lambdas = {k: v for k, v in vars(self).items() if k.startswith("lambda_")}


def algo_config(args: BaseArgs):
    """ The config of the algo selected with --algo """
    return getattr(args, f"{args.algo}_config")


def pretty_print_base_args(args: BaseArgs):
    line = "=" * 80
    print(line)
    print(f"Experiment config: {args.exp_name}  (env_variant={args.env_config.env_variant})")
    print(line)

    args.env_config.pretty_print()
    print_config(algo_config(args), f"{args.algo.upper()} Configuration")

    for item in fields(args):
        value = getattr(args, item.name)
        if not is_dataclass(value):
            print(f"  {item.name:24} = {value}")
    print(line)


@dataclass
class LaneConfig(BaseArgs):
    """ Reusable hyperparams for lane environments """
    lambda_vel: float = 1e-2
    lambda_mid_lane: float = 1e-2
    lambda_spring: float = 0.0
    lambda_damper: float = 0.0
    lambda_limit: float = -3e-4
    lambda_muscle_passive: float = 0.0


@dataclass
class SprintConfig(LaneConfig):
    env_variant = DerivedEnv.SPRINT
    pose_name = "starting_pose_run.yaml"


@dataclass
class SprintBlockStartConfig(LaneConfig):
    env_variant = DerivedEnv.SPRINT_BLOCK_START
    pose_name = "starting_pose_blockstart.yaml"
    env_defaults = dict(apply_start_noise=False, apply_swap_lr=False, default_activation=0.01)


@dataclass
class BackpedalConfig(LaneConfig):
    env_variant = DerivedEnv.BACKPEDAL
    pose_name = "starting_pose_backpedal.yaml"


@dataclass
class SideShuffleConfig(LaneConfig):
    env_variant = DerivedEnv.SIDE_SHUFFLE
    pose_name = "starting_pose_side.yaml"


@dataclass
class HurdlesConfig(LaneConfig):
    env_variant = DerivedEnv.HURDLES
    pose_name = "starting_pose_run.yaml"
    env_defaults = dict(max_episode_duration=12.0)


@dataclass
class UphillSprintConfig(LaneConfig):
    env_variant = DerivedEnv.SPRINT
    pose_name = "starting_pose_run.yaml"
    env_defaults = dict(ground_rotation=(0.0, 0.0, 0.2, 0.8))


@dataclass
class RunTheBendConfig(LaneConfig):
    env_variant = DerivedEnv.RUN_THE_BEND
    pose_name = "starting_pose_run.yaml"
    env_defaults = dict(max_episode_duration=12.0)


@dataclass
class HopConfig(LaneConfig):
    env_variant = DerivedEnv.HOP
    pose_name = "starting_pose_hop.yaml"
    env_defaults = dict(apply_swap_lr=False)


@dataclass
class CariocaConfig(LaneConfig):
    lambda_alive: float = 0.0

    env_variant = DerivedEnv.CARIOCA
    pose_name = "starting_pose_carioca.yaml"
    env_defaults = dict(apply_start_noise=False, apply_swap_lr=False)


@dataclass
class LocomotionConfig(BaseArgs):
    """ General locomotion: track a commanded horizontal velocity. """
    lambda_vel_track: float = 1e-1
    lambda_alive: float = 1e-2
    lambda_limit: float = -3e-4
    lambda_muscle_passive: float = 0.0

    env_variant = DerivedEnv.LOCOMOTION
    pose_name = "starting_pose_run.yaml"


@dataclass
class VerticalConfig(BaseArgs):
    lambda_jump: float = 1e-1
    lambda_limit: float = -3e-4
    lambda_alive: float = 1e-2

    env_variant = DerivedEnv.VERTICAL
    pose_name = "starting_pose_vertical.yaml"
    env_defaults = dict(default_activation=0.01, apply_start_noise=False)


@dataclass
class ImitationConfig(BaseArgs):
    """Track a single reference or a library of 100 Hz sprinter motions."""
    algo: Literal["sapo", "ppo"] = "sapo"
    env_config: EnvConfigImitation = field(
        default_factory=lambda: EnvConfigImitation(generalist=True, default_activation=.05))
    library: str | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.library:
            if not self.env_config.generalist:
                raise ValueError("A motion library requires generalist observations")
            self.env_config.references = read_library(Path(self.library))


def read_library(path: Path) -> tuple[str, ...]:
    refs = tuple(s.strip() for s in path.read_text().splitlines() if s.strip() and not s.lstrip().startswith("#"))
    if not refs or len(set(refs)) != len(refs):
        raise ValueError("Library must contain a nonempty list of unique reference paths")
    return refs


Config = Union[
    Annotated[ImitationConfig, tyro.conf.subcommand(name="imitation")],
    Annotated[SprintConfig, tyro.conf.subcommand(name="sprint")],
    Annotated[SprintBlockStartConfig, tyro.conf.subcommand(name="blockstart")],
    Annotated[BackpedalConfig, tyro.conf.subcommand(name="backpedal")],
    Annotated[SideShuffleConfig, tyro.conf.subcommand(name="sideshuffle")],
    Annotated[HurdlesConfig, tyro.conf.subcommand(name="hurdles")],
    Annotated[UphillSprintConfig, tyro.conf.subcommand(name="uphillsprint")],
    Annotated[RunTheBendConfig, tyro.conf.subcommand(name="sprintcurve")],
    Annotated[HopConfig, tyro.conf.subcommand(name="hop")],
    Annotated[CariocaConfig, tyro.conf.subcommand(name="carioca")],
    Annotated[VerticalConfig, tyro.conf.subcommand(name="vertical")],
    Annotated[LocomotionConfig, tyro.conf.subcommand(name="locomotion")],
]


def get_args(argv: list[str] | None = None) -> BaseArgs:
    argv = sys.argv[1:] if argv is None else argv
    options = {arg.partition("=")[0].replace("_", "-") for arg in argv if arg.startswith("--")}
    token = _env_options.set(options)
    try:
        return tyro.cli(Config, args=argv)
    finally:
        _env_options.reset(token)
