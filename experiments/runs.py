"""List, label, archive and back up saved runs.

Every run lives in data/runs/<id>/. Its config.json may carry an ``experiment``
label (set by ``--experiment`` on the training commands; dashboard runs are
labelled ``dashboard``). This tool groups runs by that label.

    .venv\\Scripts\\python.exe -m experiments.runs                          # all runs, grouped
    .venv\\Scripts\\python.exe -m experiments.runs --experiment mlp_log     # one experiment
    .venv\\Scripts\\python.exe -m experiments.runs --agent dqn_mlp
    .venv\\Scripts\\python.exe -m experiments.runs label mlp_log 42bc 5418  # set a label (id prefixes)
    .venv\\Scripts\\python.exe -m experiments.runs archive 42bc            # move to data/archive/
    .venv\\Scripts\\python.exe -m experiments.runs archive --label pilot_fix  # a whole experiment
    .venv\\Scripts\\python.exe -m experiments.runs snapshot final_r2 ppo_sweep  # zip to data/snapshots/

Archiving moves a run out of data/runs/, so the dashboard and analysis no longer
see it; nothing is deleted. Move the folder back to restore it.

A snapshot is a backup zip of whole experiments: every file of their runs except
DQN replay buffers (only needed to resume training, ~35 MB each), plus
data/results/ and an index.csv of the runs. Copy it somewhere off this computer.
"""
import argparse
import csv
import io
import shutil
import sys
import zipfile
from collections import defaultdict
from datetime import datetime

from rl.experiment_store import ACTIVE, ROOT, RUNS, read_json, write_json

ARCHIVE = ROOT / "data" / "archive"
SNAPSHOTS = ROOT / "data" / "snapshots"
SNAPSHOT_SKIP = ("replay_buffer", ".partial.", ".tmp", "STOP")
UNLABELLED = "(unlabelled)"


def load_runs() -> list[dict]:
    runs = []
    for path in RUNS.glob("*/config.json"):
        directory = path.parent
        try:
            manifest, state = read_json(path), read_json(directory / "status.json")
        except (OSError, ValueError):
            continue
        training = manifest.get("training", {})
        runs.append({"id": directory.name, "directory": directory,
                     "experiment": manifest.get("experiment", UNLABELLED),
                     "agent": manifest.get("agent", "ppo_mlp"),
                     "odor": training.get("sensory_transform", "linear"),
                     "seed": training.get("seed"), "budget": training.get("total_timesteps"),
                     "status": state.get("status"), "timesteps": state.get("timesteps", 0),
                     "created": state.get("created_at", "")[:16].replace("T", " "),
                     "evaluation": state.get("evaluation") or {}})
    return sorted(runs, key=lambda run: (run["experiment"], run["agent"], run["odor"], run["seed"] or 0, run["created"]))


def percent(evaluation: dict, key: str) -> str:
    return f"{evaluation[key]['success_rate']:.0%}" if key in evaluation else "-"


def show(runs: list[dict]) -> None:
    if not runs:
        print("No matching runs.")
        return
    groups = defaultdict(list)
    for run in runs:
        groups[run["experiment"]].append(run)
    header = f"  {'id':8}  {'agent':16} {'odor':6} {'seed':>4} {'steps':>11}  {'status':11} {'greedy':>6} {'sampled':>7} {'random':>6}  created"
    for experiment, members in groups.items():
        print(f"\n{experiment}  ({len(members)} runs)")
        print(header)
        for run in members:
            ev = run["evaluation"]
            steps = f"{run['timesteps'] / 1000:.0f}k/{run['budget'] / 1000:.0f}k" if run["budget"] else "-"
            print(f"  {run['id'][:8]}  {run['agent']:16} {run['odor']:6} {run['seed']!s:>4} {steps:>11}  "
                  f"{run['status']:11} {percent(ev, 'ppo'):>6} {percent(ev, 'ppo_stochastic'):>7} "
                  f"{percent(ev, 'random'):>6}  {run['created']}")
    print("\ngreedy = most-likely action, sampled = PPO sampling / DQN epsilon-greedy; held-out success rates.")


def resolve(prefixes: list[str], runs: list[dict]) -> list[dict]:
    chosen = []
    for prefix in prefixes:
        matches = [run for run in runs if run["id"].startswith(prefix)]
        if len(matches) != 1:
            sys.exit(f"Run id prefix {prefix!r} matches {len(matches)} runs; use more characters.")
        chosen.append(matches[0])
    return chosen


def snapshot(labels: list[str], runs: list[dict]) -> None:
    chosen = [run for run in runs if run["experiment"] in labels]
    missing = sorted(set(labels) - {run["experiment"] for run in chosen})
    if missing:
        sys.exit(f"No runs labelled {missing}. See: python -m experiments.runs")
    active = [run["id"][:8] for run in chosen if run["status"] in ACTIVE]
    if active:
        sys.exit(f"Runs still active: {active}. Snapshot when they have finished.")
    SNAPSHOTS.mkdir(parents=True, exist_ok=True)
    path = SNAPSHOTS / f"{'+'.join(labels)}_{datetime.now():%Y-%m-%d_%H%M}.zip"
    index = io.StringIO()
    writer = csv.writer(index)
    writer.writerow(["id", "experiment", "agent", "odor", "seed", "budget", "status", "greedy", "sampled", "random"])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for run in chosen:
            for file in sorted(run["directory"].iterdir()):
                if file.is_file() and not any(part in file.name for part in SNAPSHOT_SKIP):
                    archive.write(file, f"runs/{run['id']}/{file.name}")
            ev = run["evaluation"]
            writer.writerow([run["id"], run["experiment"], run["agent"], run["odor"], run["seed"], run["budget"],
                             run["status"], *(ev.get(k, {}).get("success_rate", "") for k in
                                              ("ppo", "ppo_stochastic", "random"))])
        results = ROOT / "data" / "results"
        for file in sorted(results.rglob("*")) if results.is_dir() else []:
            if file.is_file():
                archive.write(file, f"results/{file.relative_to(results).as_posix()}")
        archive.writestr("index.csv", index.getvalue())
    print(f"{len(chosen)} runs of {labels} -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    print("Copy this file off this computer (cloud drive, USB). Restore: unzip runs/ into data/runs/.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", help="Only show runs with this label")
    parser.add_argument("--agent", help="Only show runs of this agent")
    commands = parser.add_subparsers(dest="command")
    label = commands.add_parser("label", help="Set the experiment label of runs")
    label.add_argument("name")
    label.add_argument("ids", nargs="+", help="Run id prefixes (first characters are enough)")
    archive = commands.add_parser("archive", help="Move runs to data/archive/ (not deleted)")
    archive.add_argument("ids", nargs="*", help="Run id prefixes")
    archive.add_argument("--label", help="Archive every run of this experiment label")
    backup = commands.add_parser("snapshot", help="Zip whole experiments to data/snapshots/ as a backup")
    backup.add_argument("labels", nargs="+", help="Experiment labels")
    args = parser.parse_args()

    runs = load_runs()
    if args.command == "label":
        for run in resolve(args.ids, runs):
            manifest = read_json(run["directory"] / "config.json")
            manifest["experiment"] = args.name
            write_json(run["directory"] / "config.json", manifest)
            print(f"{run['id'][:8]} -> {args.name}")
        return
    if args.command == "snapshot":
        snapshot(args.labels, runs)
        return
    if args.command == "archive":
        chosen = resolve(args.ids, runs) + [run for run in runs if args.label and run["experiment"] == args.label]
        if not chosen:
            sys.exit("Nothing to archive: give run id prefixes or --label NAME.")
        ARCHIVE.mkdir(parents=True, exist_ok=True)
        for run in chosen:
            if run["status"] in ACTIVE:
                sys.exit(f"{run['id'][:8]} is {run['status']}; stop it before archiving.")
            shutil.move(str(run["directory"]), str(ARCHIVE / run["id"]))
            print(f"{run['id'][:8]} archived to {ARCHIVE / run['id']}")
        return
    show([run for run in runs if (args.experiment is None or run["experiment"] == args.experiment)
          and (args.agent is None or run["agent"] == args.agent)])


if __name__ == "__main__":
    main()
