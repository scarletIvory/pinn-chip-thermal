from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_inverse import train_inverse
from src.utils import load_config


def experiment_signature(config: dict) -> str:
    canonical = copy.deepcopy(config)
    for key in ("run_id", "output", "ablation"):
        canonical.pop(key, None)
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"))


def discover_completed(results_root: Path) -> dict[str, str]:
    completed = {}
    for config_path in results_root.glob("*/config.yaml"):
        run_dir = config_path.parent
        if not (run_dir / "summary.json").exists() or not (run_dir / "sensor_data.npz").exists():
            continue
        try:
            config = load_config(config_path)
            if "inverse" in config:
                completed[experiment_signature(config)] = str(run_dir)
        except Exception:
            continue
    return completed


def write_manifest(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sensor_count", "noise_level", "seed", "status", "run_dir", "error"],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resumable sensor-count and noise ablations")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-runs", type=int, default=0, help="0 means all pending runs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", default="results/ablation_manifest.csv")
    args = parser.parse_args()
    base = load_config(args.config)
    protocol = base["ablation"]
    results_root = Path(base["output"]["save_dir"])
    completed = discover_completed(results_root)
    if protocol.get("mode", "cartesian") == "one_factor_at_a_time":
        baseline_count = int(protocol["baseline_sensor_count"])
        baseline_noise = float(protocol["baseline_noise_level"])
        combinations = {
            (int(count), baseline_noise, int(seed))
            for count in protocol["sensor_counts"]
            for seed in protocol["seeds"]
        }
        combinations.update(
            {
                (baseline_count, float(noise), int(seed))
                for noise in protocol["noise_levels"]
                for seed in protocol["seeds"]
            }
        )
    else:
        combinations = {
            (int(count), float(noise), int(seed))
            for count in protocol["sensor_counts"]
            for noise in protocol["noise_levels"]
            for seed in protocol["seeds"]
        }
    planned = []
    configs = []
    for count, noise, seed in sorted(combinations):
                config = copy.deepcopy(base)
                config["seed"] = int(seed)
                config["sampling"]["Ndata"] = int(count)
                config["sampling"]["noise_level"] = float(noise)
                config["run_id"] = f"inverse_k_s{count}_n{float(noise):.3f}_seed{seed}"
                signature = experiment_signature(config)
                run_dir = completed.get(signature, "")
                planned.append(
                    {
                        "sensor_count": int(count),
                        "noise_level": float(noise),
                        "seed": int(seed),
                        "status": "complete" if run_dir else "pending",
                        "run_dir": run_dir,
                        "error": "",
                    }
                )
                configs.append(config)
    manifest = Path(args.manifest)
    write_manifest(planned, manifest)
    complete_count = sum(row["status"] == "complete" for row in planned)
    print(f"manifest={manifest} complete={complete_count} pending={len(planned) - complete_count}")
    if args.dry_run:
        return

    launched = 0
    for row, config in zip(planned, configs):
        if row["status"] == "complete":
            continue
        if args.max_runs > 0 and launched >= args.max_runs:
            break
        launched += 1
        try:
            run_dir = train_inverse(config)
            row.update({"status": "complete", "run_dir": str(run_dir), "error": ""})
        except Exception as error:
            failure_dir = results_root / "failures"
            failure_dir.mkdir(parents=True, exist_ok=True)
            (failure_dir / f"{config['run_id']}.txt").write_text(repr(error), encoding="utf-8")
            row.update({"status": "failure", "error": repr(error)})
            print(f"FAILED {config['run_id']}: {error}", file=sys.stderr)
        write_manifest(planned, manifest)
    print(f"launched={launched}")


if __name__ == "__main__":
    main()
