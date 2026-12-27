from dataclasses import asdict
from enum import Enum
from pathlib import Path

import yaml


class RunPaths:
    def __init__(self, exp_name: str):
        if not exp_name or Path(exp_name).name != exp_name or exp_name == "..":
            raise ValueError("Experiment name must be a single directory name")
        self.log_dir = Path("runs") / exp_name
        self.checkpoints = self.log_dir / "checkpoints"
        self.trajectories = self.log_dir / "trajectories"
        self.frames = self.log_dir / "frames"
        self.analytics = self.log_dir / "analytics"

    def checkpoint(self, global_step: int) -> Path:
        return self.checkpoints / f"{global_step}.pt"

    def save_config(self, args, envs):
        def fields(items):
            return {k: v.name if isinstance(v, Enum) else v for k, v in items}

        config = asdict(args, dict_factory=fields)
        for key in list(config):
            if key.endswith("_config") and key not in ("env_config", f"{args.algo}_config"):
                del config[key]
        config["env_config"]["reward_lambdas"] = envs.reward_lambdas
        config["env_config"]["max_episode_duration"] = envs.max_episode_duration
        self.log_dir.mkdir(parents=True, exist_ok=True)
        path = self.log_dir / "config.yaml"
        if not (args.resume and path.exists()):
            path.write_text(yaml.safe_dump(config, sort_keys=False))


def find_latest_checkpoint(exp_prefix: str, *, exact: bool = False):
    """ Prefer runs, falling back to the original models/<name>/<name>_<step>.pt layout. """
    if not exp_prefix:
        return None, None, None

    for root in (Path("runs"), Path("models")):
        if not root.is_dir():
            continue
        legacy = root.name == "models"
        candidates = []
        for run in root.iterdir():
            if run.name != exp_prefix and (exact or not run.name.startswith(f"{exp_prefix}_")):
                continue
            folder = run if legacy else run / "checkpoints"
            for path in folder.glob("*.pt"):
                step = path.stem
                if legacy:
                    name, _, step = step.rpartition("_")
                    if name != run.name:
                        continue
                if step.isdecimal() and path.is_file():
                    candidates.append((int(step), run.name, path))
        if candidates:
            step, name, path = max(candidates)
            return str(path), name, step
    return None, None, None
