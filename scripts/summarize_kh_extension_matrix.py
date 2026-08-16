from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SEEDS = {7, 42, 123, 2026, 31415}
GROUPS = {
    "k_low": ("p3", "configs/pinn_inverse_kh_init_k_low.yaml"),
    "k_high": ("p3", "configs/pinn_inverse_kh_init_k_high.yaml"),
    "h_low": ("p3", "configs/pinn_inverse_kh_init_h_low.yaml"),
    "h_high": ("p3", "configs/pinn_inverse_kh_init_h_high.yaml"),
    "sensors8": ("p4", "configs/pinn_inverse_kh_sensors8.yaml"),
    "sensors32": ("p4", "configs/pinn_inverse_kh_sensors32.yaml"),
    "noise001": ("p5", "configs/pinn_inverse_kh_noise001.yaml"),
}
REQUIRED = (
    "config.yaml", "environment.txt", "metrics.csv", "sensor_data.npz", "summary.json",
    "checkpoint_best.pt", "checkpoint_last.pt", "reference_fdm.npz", "train.log",
)
METRICS = ("relative_l2", "k_relative_error_percent", "h_relative_error_percent")
THRESHOLDS = {"relative_l2": 0.05, "k_relative_error_percent": 5.0, "h_relative_error_percent": 10.0}


def normalized(config: dict) -> dict:
    value = json.loads(json.dumps(config))
    value["seed"] = "<seed>"
    value["run_id"] = "<run-id>"
    return value


def completed_runs(manifest: Path, group: str) -> dict[int, Path]:
    with manifest.open(newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    selected: dict[int, Path] = {}
    for record in records:
        if record["group"] == group and record["status"] == "completed":
            selected[int(record["seed"])] = ROOT / record["run_dir"]
    if set(selected) != SEEDS:
        raise ValueError(f"{group}: expected seeds {sorted(SEEDS)}, found {sorted(selected)}")
    return selected


def audit_run(run_dir: Path, expected: dict, seed: int) -> dict:
    missing = [name for name in REQUIRED if not (run_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"{run_dir}: missing {missing}")
    actual = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    if normalized(actual) != normalized(expected) or int(actual["seed"]) != seed:
        raise ValueError(f"{run_dir}: config fidelity failed")
    sensor = np.load(run_dir / "sensor_data.npz")
    all_points = sensor["all_points"]
    train_points = sensor["train_points"]
    validation_points = sensor["validation_points"]
    spatial = len(np.unique(all_points[:, :2], axis=0))
    all_times = set(np.unique(all_points[:, 2]).tolist())
    train_times = set(np.unique(train_points[:, 2]).tolist())
    validation_times = set(np.unique(validation_points[:, 2]).tolist())
    if spatial != int(expected["sampling"]["Ndata"]):
        raise ValueError(f"{run_dir}: spatial sensor count {spatial}")
    if len(all_times) != 20 or not train_times.isdisjoint(validation_times) or train_times | validation_times != all_times:
        raise ValueError(f"{run_dir}: held-out time-slice protocol failed")
    history = pd.read_csv(run_dir / "metrics.csv")
    validation = history.dropna(subset=["validation_data_loss"])
    selected = validation.loc[validation["validation_data_loss"].idxmin()]
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    best = summary["best"]
    if int(best["epoch"]) != int(selected["epoch"]) or not np.isclose(best["validation_data_loss"], selected["validation_data_loss"], rtol=1e-6):
        raise ValueError(f"{run_dir}: checkpoint was not selected by minimum validation MSE")
    best_checkpoint = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=True)
    last_checkpoint = torch.load(run_dir / "checkpoint_last.pt", map_location="cpu", weights_only=True)
    if int(best_checkpoint["epoch"]) != int(best["epoch"]) or int(last_checkpoint["epoch"]) != 10000:
        raise ValueError(f"{run_dir}: checkpoint integrity failed")
    passed = all(float(best[name]) <= limit for name, limit in THRESHOLDS.items())
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "seed": seed,
        "passed": passed,
        "initial_k": float(actual["inverse"]["initial_k"]),
        "initial_h": float(actual["inverse"]["initial_h"]),
        "sensor_count": int(actual["sampling"]["Ndata"]),
        "noise_level": float(actual["sampling"]["noise_level"]),
        **best,
    }


def summarize_group(group: str, manifest: Path) -> tuple[pd.DataFrame, dict]:
    stage, config_relative = GROUPS[group]
    expected = yaml.safe_load((ROOT / config_relative).read_text(encoding="utf-8"))
    rows = [audit_run(path, expected, seed) for seed, path in sorted(completed_runs(manifest, group).items())]
    frame = pd.DataFrame(rows)
    numeric = frame.select_dtypes(include="number")
    report = {
        "stage": stage,
        "group": group,
        "config": config_relative,
        "run_count": len(frame),
        "success_count": int(frame["passed"].sum()),
        "failure_count": int((~frame["passed"]).sum()),
        "thresholds": THRESHOLDS,
        "mean": numeric.mean().to_dict(),
        "sample_std": numeric.std(ddof=1).fillna(0.0).to_dict(),
        "runs": frame[["run_id", "seed", "passed"]].to_dict(orient="records"),
    }
    prefix = ROOT / f"results/metrics/kh_extension_{group}_5seed"
    frame.to_csv(f"{prefix}.csv", index=False)
    Path(f"{prefix}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    figure, axes = plt.subplots(2, 1, figsize=(8, 8), constrained_layout=True)
    for axis, parameter in zip(axes, ("k", "h")):
        for row in rows:
            history = pd.read_csv(Path(row["run_dir"]) / "metrics.csv")
            axis.plot(history["epoch"], history[parameter], label=f"seed {row['seed']}")
        axis.axhline(float(frame[f"true_{parameter}"].iloc[0]), color="black", linestyle="--", label=f"true {parameter}")
        axis.set(xlabel="epoch", ylabel=parameter, title=f"{group}: {parameter} trajectory")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.savefig(f"{prefix}_trajectories.png", dpi=180)
    plt.close(figure)
    return frame, report


def baseline_rows(stage: str) -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "results/metrics/pinn_inverse_kh_formal_5seed.csv")
    labels = {"p3": "baseline", "p4": "sensors36", "p5": "noise000"}
    frame.insert(0, "group", labels[stage])
    frame.insert(0, "stage", stage)
    return frame


def plot_comparison(summary: pd.DataFrame, stage: str, output: Path) -> None:
    groups = list(dict.fromkeys(summary["group"]))
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, metric in zip(axes, METRICS):
        means = [summary.loc[summary["group"] == group, metric].mean() for group in groups]
        stds = [summary.loc[summary["group"] == group, metric].std(ddof=1) for group in groups]
        axis.errorbar(range(len(groups)), means, yerr=stds, marker="o", capsize=4)
        axis.set_xticks(range(len(groups)), groups, rotation=25, ha="right")
        axis.set_ylabel(metric)
        axis.grid(True, alpha=0.25)
    figure.suptitle(f"{stage.upper()} five-seed comparison")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly audit and summarize completed k+h extension groups")
    parser.add_argument("--stages", nargs="+", choices=["p3", "p4", "p5"], required=True)
    parser.add_argument("--manifest", default="results/manifests/kh_extension_matrix.csv")
    args = parser.parse_args()
    manifest = ROOT / args.manifest
    all_frames = []
    all_reports = {}
    for group, (stage, _) in GROUPS.items():
        if stage in args.stages:
            frame, report = summarize_group(group, manifest)
            frame.insert(0, "group", group)
            frame.insert(0, "stage", stage)
            all_frames.append(frame)
            all_reports[group] = report
    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv(ROOT / "results/metrics/kh_extension_matrix.csv", index=False)
    (ROOT / "results/metrics/kh_extension_matrix.json").write_text(
        json.dumps({"groups": all_reports}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for stage in args.stages:
        subset = combined[combined["stage"] == stage]
        if not subset.empty:
            comparison = pd.concat([baseline_rows(stage), subset], ignore_index=True)
            comparison.to_csv(ROOT / f"results/metrics/kh_extension_{stage}_comparison.csv", index=False)
            plot_comparison(comparison, stage, ROOT / f"results/metrics/kh_extension_{stage}_comparison.png")
    print(f"summarized {len(combined)} runs across {len(all_reports)} groups")


if __name__ == "__main__":
    main()
