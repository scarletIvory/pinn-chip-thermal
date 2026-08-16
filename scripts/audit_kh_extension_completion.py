from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SEEDS = {7, 42, 123, 2026, 31415}
STAGE_GROUPS = {
    "p3": ("k_low", "k_high", "h_low", "h_high"),
    "p4": ("sensors8", "sensors32"),
    "p5": ("noise001",),
}
METRICS = ("relative_l2", "k_relative_error_percent", "h_relative_error_percent")


def add(checks: list[dict], passed: bool, label: str, evidence: str) -> None:
    checks.append({"passed": bool(passed), "label": label, "evidence": evidence})


def main() -> None:
    parser = argparse.ArgumentParser(description="Completion audit for P3/P4/P5 k+h extensions")
    parser.add_argument("--stages", nargs="+", choices=["p3", "p4", "p5"], required=True)
    parser.add_argument("--manifest", default="results/manifests/kh_extension_matrix.csv")
    parser.add_argument("--output", default="results/kh_extension_completion_audit.json")
    args = parser.parse_args()
    checks: list[dict] = []

    config_audit_path = ROOT / "results/kh_extension_config_audit.json"
    config_audit = json.loads(config_audit_path.read_text(encoding="utf-8"))
    add(checks, config_audit["status"] == "passed", "frozen config differences", str(config_audit_path))

    manifest_path = ROOT / args.manifest
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    combined_path = ROOT / "results/metrics/kh_extension_matrix.csv"
    combined = pd.read_csv(combined_path)

    for stage in args.stages:
        for group in STAGE_GROUPS[stage]:
            completed = [row for row in manifest if row["group"] == group and row["status"] == "completed"]
            latest = {int(row["seed"]): row for row in completed}
            add(checks, set(latest) == SEEDS, f"{group}: five fixed seeds in manifest", str(manifest_path))
            for seed, row in latest.items():
                run_dir = ROOT / row["run_dir"]
                add(checks, run_dir.is_dir(), f"{group} seed {seed}: run directory retained", str(run_dir))
                add(checks, float(row["elapsed_seconds"]) > 0 and not row["error"], f"{group} seed {seed}: successful execution record", str(manifest_path))
            csv_path = ROOT / f"results/metrics/kh_extension_{group}_5seed.csv"
            json_path = ROOT / f"results/metrics/kh_extension_{group}_5seed.json"
            trajectory_path = ROOT / f"results/metrics/kh_extension_{group}_5seed_trajectories.png"
            frame = pd.read_csv(csv_path)
            report = json.loads(json_path.read_text(encoding="utf-8"))
            add(checks, set(frame["seed"].astype(int)) == SEEDS and len(frame) == 5, f"{group}: strict five-seed aggregate", str(csv_path))
            add(checks, report["run_count"] == 5 and report["success_count"] + report["failure_count"] == 5, f"{group}: outcome counts", str(json_path))
            add(checks, trajectory_path.is_file(), f"{group}: parameter trajectories", str(trajectory_path))
            for metric in METRICS:
                add(checks, np.isclose(frame[metric].mean(), report["mean"][metric], rtol=1e-10), f"{group}: {metric} mean", str(json_path))
                add(checks, np.isclose(frame[metric].std(ddof=1), report["sample_std"][metric], rtol=1e-10), f"{group}: {metric} sample std", str(json_path))
        comparison_csv = ROOT / f"results/metrics/kh_extension_{stage}_comparison.csv"
        comparison = ROOT / f"results/metrics/kh_extension_{stage}_comparison.png"
        add(checks, comparison_csv.is_file(), f"{stage}: baseline-inclusive comparison table", str(comparison_csv))
        add(checks, comparison.is_file(), f"{stage}: comparison figure", str(comparison))

    expected_rows = sum(len(STAGE_GROUPS[stage]) * 5 for stage in args.stages)
    relevant = combined[combined["stage"].isin(args.stages)]
    add(checks, len(relevant) == expected_rows, "combined matrix row count", str(combined_path))

    failed = [check for check in checks if not check["passed"]]
    payload = {
        "status": "passed" if not failed else "failed",
        "stages": args.stages,
        "passed": len(checks) - len(failed),
        "failed": len(failed),
        "checks": checks,
    }
    output = ROOT / args.output
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{payload['status']}: {payload['passed']}/{len(checks)} checks passed")
    print(output)
    if failed:
        for item in failed:
            print(f"FAILED: {item['label']} -> {item['evidence']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
