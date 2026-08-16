from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


SEEDS = {7, 42, 123, 2026, 31415}
GROUPS = {
    "h-only": {
        "config": "configs/pinn_inverse_h_formal.yaml",
        "aggregate": "results/metrics/pinn_inverse_h_formal_5seed",
        "targets": ["h"],
        "tf": 0.5,
        "sensor_count": 16,
        "thresholds": {"relative_l2": 0.05, "h_relative_error_percent": 10.0},
    },
    "k+h": {
        "config": "configs/pinn_inverse_kh_formal.yaml",
        "aggregate": "results/metrics/pinn_inverse_kh_formal_5seed",
        "targets": ["k", "h"],
        "tf": 2.0,
        "sensor_count": 36,
        "thresholds": {
            "relative_l2": 0.05,
            "k_relative_error_percent": 5.0,
            "h_relative_error_percent": 10.0,
        },
    },
}


def normalized_config(config: dict) -> dict:
    result = json.loads(json.dumps(config))
    result["seed"] = "<formal-seed>"
    result["run_id"] = "<formal-run-id>"
    return result


def check(condition: bool, label: str, evidence: str, checks: list[dict]) -> None:
    checks.append({"label": label, "passed": bool(condition), "evidence": evidence})


def audit_group(root: Path, name: str, spec: dict, checks: list[dict]) -> None:
    config_path = root / spec["config"]
    aggregate_csv = root / f"{spec['aggregate']}.csv"
    aggregate_json = root / f"{spec['aggregate']}.json"
    trajectory = root / f"{spec['aggregate']}_trajectories.png"
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(aggregate_csv)
    aggregate = json.loads(aggregate_json.read_text(encoding="utf-8"))

    check(config_path.is_file(), f"{name}: formal config", str(config_path), checks)
    check(set(frame["seed"].astype(int)) == SEEDS and len(frame) == 5, f"{name}: five fixed seeds", str(aggregate_csv), checks)
    check(aggregate["run_count"] == 5 and aggregate["failure_count"] == 0, f"{name}: aggregate completeness", str(aggregate_json), checks)
    check(trajectory.is_file(), f"{name}: trajectory figure", str(trajectory), checks)
    check(base["inverse"]["targets"] == spec["targets"], f"{name}: inverse targets", str(config_path), checks)
    check(float(base["problem"]["tf"]) == spec["tf"], f"{name}: frozen time horizon", str(config_path), checks)
    check(int(base["sampling"]["Ndata"]) == spec["sensor_count"], f"{name}: frozen sensor count", str(config_path), checks)
    check(base["sampling"]["sensor_layout"] == "boundary_inclusive", f"{name}: frozen layout", str(config_path), checks)
    check(float(base["sampling"]["noise_level"]) == 0.0, f"{name}: zero-noise scope", str(config_path), checks)
    check(int(base["training"]["epochs"]) == 10000, f"{name}: frozen epoch budget", str(config_path), checks)

    recomputed_rows = []
    for record in frame.to_dict(orient="records"):
        run_dir = root / "results" / str(record["run_id"])
        required = [
            "config.yaml",
            "environment.txt",
            "metrics.csv",
            "sensor_data.npz",
            "summary.json",
            "checkpoint_best.pt",
            "checkpoint_last.pt",
            "reference_fdm.npz",
            "train.log",
        ]
        missing = [item for item in required if not (run_dir / item).is_file()]
        check(not missing, f"{name} seed {int(record['seed'])}: required artifacts", f"{run_dir}; missing={missing}", checks)

        run_config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        check(normalized_config(run_config) == normalized_config(base), f"{name} seed {int(record['seed'])}: config fidelity", str(run_dir / "config.yaml"), checks)

        sensor = np.load(run_dir / "sensor_data.npz")
        all_points = sensor["all_points"]
        train_points = sensor["train_points"]
        validation_points = sensor["validation_points"]
        spatial_count = len(np.unique(all_points[:, :2], axis=0))
        all_times = set(np.unique(all_points[:, 2]).tolist())
        train_times = set(np.unique(train_points[:, 2]).tolist())
        validation_times = set(np.unique(validation_points[:, 2]).tolist())
        check(spatial_count == spec["sensor_count"], f"{name} seed {int(record['seed'])}: spatial sensors", str(run_dir / "sensor_data.npz"), checks)
        check(len(all_times) == 20 and train_times.isdisjoint(validation_times) and train_times | validation_times == all_times, f"{name} seed {int(record['seed'])}: held-out time slices", str(run_dir / "sensor_data.npz"), checks)

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        best = summary["best"]
        history = pd.read_csv(run_dir / "metrics.csv")
        validation_rows = history.dropna(subset=["validation_data_loss"])
        selected = validation_rows.loc[validation_rows["validation_data_loss"].idxmin()]
        check(int(best["epoch"]) == int(selected["epoch"]), f"{name} seed {int(record['seed'])}: validation-only checkpoint epoch", str(run_dir / "metrics.csv"), checks)
        check(np.isclose(float(best["validation_data_loss"]), float(selected["validation_data_loss"]), rtol=1e-6), f"{name} seed {int(record['seed'])}: minimum validation MSE", str(run_dir / "summary.json"), checks)

        best_checkpoint = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu", weights_only=True)
        last_checkpoint = torch.load(run_dir / "checkpoint_last.pt", map_location="cpu", weights_only=True)
        check(int(best_checkpoint["epoch"]) == int(best["epoch"]), f"{name} seed {int(record['seed'])}: best checkpoint integrity", str(run_dir / "checkpoint_best.pt"), checks)
        check(int(last_checkpoint["epoch"]) == 10000, f"{name} seed {int(record['seed'])}: last checkpoint integrity", str(run_dir / "checkpoint_last.pt"), checks)

        passed = all(float(best[metric]) <= limit for metric, limit in spec["thresholds"].items())
        check(passed and bool(record["passed"]), f"{name} seed {int(record['seed'])}: preregistered thresholds", str(run_dir / "summary.json"), checks)
        recomputed_rows.append(best)

    recomputed = pd.DataFrame(recomputed_rows)
    for metric in spec["thresholds"]:
        expected_mean = float(recomputed[metric].mean())
        expected_std = float(recomputed[metric].std(ddof=1))
        check(np.isclose(expected_mean, float(aggregate["mean"][metric]), rtol=1e-10), f"{name}: {metric} mean", str(aggregate_json), checks)
        check(np.isclose(expected_std, float(aggregate["sample_std"][metric]), rtol=1e-10), f"{name}: {metric} sample std", str(aggregate_json), checks)
    check(int(frame["passed"].sum()) == 5 and aggregate["success_count"] == 5, f"{name}: success count 5/5", str(aggregate_json), checks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Requirement-level audit for the Robin inverse extension")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="results/robin_extension_completion_audit.json")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    checks: list[dict] = []

    for name, spec in GROUPS.items():
        audit_group(root, name, spec, checks)

    for relative in (
        "results/pinn_inverse_h_20260816-020743",
        "results/pinn_inverse_kh_dev_frozen_seed314159_20260816-051024",
        "results/pinn_inverse_k_smoke_20260816-060718",
        "results/metrics/h_identifiability_screen_v2.csv",
        "results/metrics/kh_identifiability_design.csv",
        "README.md",
        "EVIDENCE.md",
        "EXPERIMENT_LOG.md",
        "FAILURE_CASES.md",
        "TONIGHT_EXECUTION_PLAN_2026-08-15.md",
        "PINN_Robin联合反演_RA实验报告_2026-08-16.md",
    ):
        path = root / relative
        check(path.exists(), f"evidence retained: {relative}", str(path), checks)

    source = (root / "src/train_inverse.py").read_text(encoding="utf-8")
    selection_start = source.index("if validation_data_loss < best_validation:")
    selection_end = source.index("records.append(row)", selection_start)
    selection_block = source[selection_start:selection_end]
    check("relative_error" not in selection_block and "true_values" not in selection_block, "checkpoint selection excludes parameter truth", "src/train_inverse.py validation selection block", checks)

    legacy_dir = root / "results/pinn_inverse_k_smoke_20260816-060718"
    legacy_summary = json.loads((legacy_dir / "summary.json").read_text(encoding="utf-8"))
    legacy_config = yaml.safe_load((legacy_dir / "config.yaml").read_text(encoding="utf-8"))
    legacy_metrics = pd.read_csv(legacy_dir / "metrics.csv")
    check("targets" not in legacy_config["inverse"], "legacy k-only config remains implicit", str(legacy_dir / "config.yaml"), checks)
    check(all(key in legacy_summary["best"] for key in ("k", "estimated_k", "true_k", "k_relative_error_percent")), "legacy k-only summary compatibility", str(legacy_dir / "summary.json"), checks)
    check("h" not in legacy_metrics.columns and {"k", "estimated_k", "true_k"}.issubset(legacy_metrics.columns), "legacy k-only metrics compatibility", str(legacy_dir / "metrics.csv"), checks)

    failed = [item for item in checks if not item["passed"]]
    payload = {
        "status": "passed" if not failed else "failed",
        "root": str(root),
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "checks": checks,
    }
    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{payload['status']}: {payload['passed']}/{len(checks)} checks passed")
    print(output)
    if failed:
        for item in failed:
            print(f"FAILED: {item['label']} -> {item['evidence']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
