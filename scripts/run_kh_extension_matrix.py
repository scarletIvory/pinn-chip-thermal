from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_inverse import train_inverse
from src.utils import load_config


SEEDS = (7, 42, 123, 2026, 31415)
GROUPS = (
    ("p3", "k_low", "configs/pinn_inverse_kh_init_k_low.yaml"),
    ("p3", "k_high", "configs/pinn_inverse_kh_init_k_high.yaml"),
    ("p3", "h_low", "configs/pinn_inverse_kh_init_h_low.yaml"),
    ("p3", "h_high", "configs/pinn_inverse_kh_init_h_high.yaml"),
    ("p4", "sensors8", "configs/pinn_inverse_kh_sensors8.yaml"),
    ("p4", "sensors32", "configs/pinn_inverse_kh_sensors32.yaml"),
    ("p5", "noise001", "configs/pinn_inverse_kh_noise001.yaml"),
)
FIELDS = (
    "stage", "group", "config", "seed", "status", "run_dir", "started_at",
    "completed_at", "elapsed_seconds", "error",
)
REQUIRED = (
    "config.yaml", "environment.txt", "metrics.csv", "sensor_data.npz",
    "summary.json", "checkpoint_best.pt", "checkpoint_last.pt", "reference_fdm.npz",
    "train.log",
)


def complete_run(path_value: str) -> bool:
    path = ROOT / path_value
    return bool(path_value) and all((path / name).is_file() for name in REQUIRED)


def read_manifest(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def append_manifest(path: Path, row: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({name: row.get(name, "") for name in FIELDS})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen k+h extension matrix with resume support")
    parser.add_argument("--stages", nargs="+", choices=["p3", "p4", "p5"], required=True)
    parser.add_argument("--manifest", default="results/manifests/kh_extension_matrix.csv")
    parser.add_argument("--max-runs", type=int, default=0, help="0 means all pending runs")
    parser.add_argument("--deadline-minutes", type=float, default=0.0, help="0 disables the deadline")
    parser.add_argument("--reserve-minutes", type=float, default=25.0)
    parser.add_argument("--estimated-run-minutes", type=float, default=8.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--development", action="store_true", help="Run a non-formal short chain check")
    parser.add_argument("--development-epochs", type=int, default=10)
    args = parser.parse_args()

    if args.development and (args.max_runs != 1 or len(args.stages) != 1):
        raise ValueError("Development mode requires exactly one stage and --max-runs 1")
    manifest = ROOT / args.manifest
    prior = read_manifest(manifest)
    completed = {
        (row["stage"], row["group"], int(row["seed"]))
        for row in prior
        if row["status"] == "completed" and complete_run(row["run_dir"])
    }
    queue = []
    for stage, group, config_path in GROUPS:
        if stage not in args.stages:
            continue
        for seed in SEEDS:
            key = (stage, group, seed)
            if key not in completed:
                queue.append((stage, group, config_path, seed))
    if args.max_runs > 0:
        queue = queue[: args.max_runs]

    print(json.dumps({"dry_run": args.dry_run, "development": args.development, "pending": queue}, indent=2))
    if args.dry_run:
        return

    started_window = time.monotonic()
    for stage, group, config_path, seed in queue:
        elapsed_minutes = (time.monotonic() - started_window) / 60.0
        needed = args.reserve_minutes + args.estimated_run_minutes
        if args.deadline_minutes > 0 and elapsed_minutes + needed > args.deadline_minutes:
            print(f"deadline guard: elapsed={elapsed_minutes:.2f}m needed={needed:.2f}m")
            break
        config = copy.deepcopy(load_config(ROOT / config_path))
        config["seed"] = seed
        if args.development:
            config["training"]["epochs"] = args.development_epochs
            config["training"]["eval_interval"] = min(args.development_epochs, 10)
            config["training"]["log_interval"] = min(args.development_epochs, 10)
            config["run_id"] = f"pinn_inverse_kh_extension_dev_{group}_seed{seed}"
        else:
            config["run_id"] = f"pinn_inverse_kh_{stage}_{group}_seed{seed}"
        started_at = datetime.now().isoformat(timespec="seconds")
        run_started = time.monotonic()
        row: dict[str, object] = {
            "stage": stage, "group": group, "config": config_path, "seed": seed,
            "status": "failed", "run_dir": "", "started_at": started_at,
            "completed_at": "", "elapsed_seconds": "", "error": "",
        }
        try:
            run_dir = train_inverse(config)
            row["status"] = "development" if args.development else "completed"
            row["run_dir"] = str(run_dir).replace("\\", "/")
        except Exception:
            row["error"] = traceback.format_exc().replace("\n", " | ")
        finally:
            row["completed_at"] = datetime.now().isoformat(timespec="seconds")
            row["elapsed_seconds"] = f"{time.monotonic() - run_started:.3f}"
            append_manifest(manifest, row)
            print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
