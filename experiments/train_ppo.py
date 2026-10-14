"""Isolated worker entry point: python -m experiments.train_ppo --run-dir PATH."""
import argparse
from dataclasses import asdict, fields as dataclass_fields
from pathlib import Path
from uuid import uuid4
from config import FruitEnvConfig
from rl.experiment_store import RUNS, write_json
from rl.ppo_training import AGENTS, TrainingConfig, architecture_label, initial_status, tie_odor_pair, train_run


def run_batch(directories, resume: bool = False) -> bool:
    """Train prepared runs in order; runs stopped while waiting are cancelled."""
    from rl.experiment_store import read_json
    ok = True
    for directory in directories:
        state = read_json(directory / "status.json")
        if (directory / "STOP").exists() and state["status"] == "queued":
            state.update(status="stopped", message="Cancelled before training started.")
            write_json(directory / "status.json", state)
            print(f"{directory.name}: cancelled", flush=True)
            continue
        print(f"{directory.name}: {'resuming' if resume else 'training'}", flush=True)
        train_run(directory, resume=resume)
        state = read_json(directory / "status.json")
        print(f"{directory.name}: {state['status']}: {state.get('message', '')}", flush=True)
        ok = ok and state["status"] != "failed"
    return ok

def override_parser(config_class, reserved: tuple[str, ...], hint: str):
    """Parse ``name=value`` for a field of ``config_class``, converted to that field's type."""
    fields = {field.name: field for field in dataclass_fields(config_class)}

    def parse(text: str) -> tuple[str, object]:
        name, separator, value = text.partition("=")
        if not separator or name not in fields or name in reserved:
            raise argparse.ArgumentTypeError(f"{text!r}: use NAME=VALUE with a {config_class.__name__} field {hint}")
        kind = type(fields[name].default)
        try:
            if kind is bool:
                if value.lower() not in ("true", "false", "1", "0"):
                    raise ValueError("expected true or false")
                return name, value.lower() in ("true", "1")
            return name, kind(float(value)) if kind is int else kind(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{text!r}: {exc}") from exc
    return parse


parse_override = override_parser(
    TrainingConfig, ("seed", "total_timesteps", "evaluation_episodes", "sensory_transform", "agent"),
    "other than seed, steps, episodes, odor input or agent (they have their own options)")
parse_environment = override_parser(
    FruitEnvConfig, ("seed", "render_mode", "render_size", "render_fps"), "other than seed or rendering")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, nargs="+",
                        help="Prepared run directories (worker mode); trained one after another")
    parser.add_argument("--resume", action="store_true",
                        help="Continue --run-dir runs from their last model.zip checkpoint")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, nargs="+", default=[42],
                        help="One or more training seeds; each becomes its own run, trained in order")
    parser.add_argument("--evaluation-episodes", type=int, default=100)
    parser.add_argument("--agent", choices=AGENTS, default="ppo_mlp")
    parser.add_argument("--experiment", default="scratch",
                        help="Label grouping this run with related runs (see experiments.runs)")
    parser.add_argument("--sensory-transform", choices=["log", "linear"], default="log",
                        help="Fixed odor transduction before the policy; 'linear' is the pre-fix ablation")
    parser.add_argument("--set", metavar="NAME=VALUE", action="append", default=[], type=parse_override,
                        help="Override a TrainingConfig field, e.g. --set learning_rate=0.001 (repeatable)")
    parser.add_argument("--env", metavar="NAME=VALUE", action="append", default=[], type=parse_environment,
                        help="Override a FruitEnvConfig field, e.g. --env odor_noise_std=0.02 (repeatable). "
                             "With receptor channels the odor pair follows each seed unless odor_profile_seed is set")
    args = parser.parse_args()
    directories = args.run_dir
    if directories is None:
        try:
            FruitEnvConfig(**dict(args.env))
        except ValueError as exc:
            parser.error(f"--env: {exc}")
        directories = []
        for seed in args.seed:
            settings = TrainingConfig(total_timesteps=args.steps, seed=seed,
                                      evaluation_episodes=args.evaluation_episodes,
                                      sensory_transform=args.sensory_transform, agent=args.agent,
                                      **dict(args.set))
            environment = FruitEnvConfig(seed=seed, **dict(args.env))
            if "odor_profile_seed" not in dict(args.env):
                environment = tie_odor_pair(environment, seed)
            run_id = uuid4().hex
            directory = RUNS / run_id
            directory.mkdir(parents=True)
            write_json(directory / "config.json", {"experiment": args.experiment, "agent": args.agent,
                       "environment": asdict(environment), "training": asdict(settings),
                       "architecture": architecture_label(settings), "device": "cpu",
                       "overrides": dict(args.set)})
            write_json(directory / "status.json", initial_status(run_id, settings))
            print(f"Run artifacts: {directory}", flush=True)
            directories.append(directory)
    if not run_batch(directories, resume=args.resume):
        raise SystemExit(1)
