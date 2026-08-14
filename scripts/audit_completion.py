from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit implementation-manual completion evidence")
    parser.add_argument("--root", default=".")
    parser.add_argument("--output", default="results/completion_audit.json")
    args = parser.parse_args()
    root = Path(args.root)
    checks: list[dict] = []

    def check(name: str, condition: bool, evidence: str) -> None:
        checks.append({"name": name, "passed": bool(condition), "evidence": evidence})

    required_project_files = [
        "README.md",
        "EVIDENCE.md",
        "EXPERIMENT_LOG.md",
        "FAILURE_CASES.md",
        "requirements.txt",
        "configs/fdm_base.yaml",
        "configs/pinn_forward.yaml",
        "configs/pinn_inverse_k.yaml",
    ]
    check(
        "project deliverables",
        all((root / value).is_file() for value in required_project_files),
        ", ".join(required_project_files),
    )

    config_text = "\n".join(path.read_text(encoding="utf-8") for path in (root / "configs").glob("*.yaml"))
    check("configs avoid absolute paths", "C:\\" not in config_text and "/home/" not in config_text, "configs/*.yaml")

    fdm_files = [
        root / "results/fdm_base_20260814-153607/reference_fdm.npz",
        root / "results/fdm_convergence_20260814-153518/grid_convergence.csv",
        root / "results/fdm_convergence_20260814-153518/figures/grid_convergence.png",
    ]
    check("FDM baseline and grid convergence", all(path.is_file() for path in fdm_files), str(fdm_files))

    common_run_files = {
        "config.yaml",
        "environment.txt",
        "train.log",
        "metrics.csv",
        "summary.json",
        "checkpoint_best.pt",
        "checkpoint_last.pt",
        "reference_fdm.npz",
    }
    formal_runs = [
        "pinn_forward_20260814-154140",
        "pinn_forward_seed123_20260814-162114",
        "pinn_forward_seed2026_20260814-162603",
        "pinn_inverse_k_20260814-160134",
        "pinn_inverse_k_seed123_20260814-160717",
        "pinn_inverse_k_seed2026_20260814-161213",
        "pinn_forward_phased_seed42_20260814-185631",
        "pinn_forward_phased_seed123_20260814-190119",
        "pinn_forward_phased_seed2026_20260814-190559",
        "pinn_inverse_k_init002_20260814-191648",
        "pinn_inverse_k_init015_20260814-192207",
    ]
    complete_formal_runs = True
    for run_id in formal_runs:
        run_dir = root / "results" / run_id
        complete_formal_runs &= run_dir.is_dir() and all((run_dir / name).is_file() for name in common_run_files)
    check("formal run artifacts", complete_formal_runs, f"{len(formal_runs)} explicit formal run directories")

    fair_audit = json.loads((root / "results/metrics/pinn_vs_mlp_sensor_audit.json").read_text(encoding="utf-8"))
    fair_pairs = fair_audit.get("pairs", fair_audit.get("audits", []))
    fair_ok = len(fair_pairs) == 3 and all(
        float(item.get("max_coordinate_difference", item.get("coordinate_max_abs_diff", 1.0))) == 0.0
        and float(item.get("max_temperature_difference", item.get("temperature_max_abs_diff", 1.0))) == 0.0
        for item in fair_pairs
    )
    check("PINN vs MLP identical observations", fair_ok, "results/metrics/pinn_vs_mlp_sensor_audit.json")

    manifest = pd.read_csv(root / "results/ablation_manifest.csv")
    summary_rows = len(pd.read_csv(root / "results/experiment_summary.csv"))
    check(
        "21-run one-factor ablation",
        len(manifest) == 21 and (manifest["status"] == "complete").all() and summary_rows == 21,
        "results/ablation_manifest.csv and results/experiment_summary.csv",
    )

    e6_runs = [root / "results" / value for value in formal_runs[6:9]]
    switches_ok = True
    for run in e6_runs:
        metrics = pd.read_csv(run / "metrics.csv").set_index("epoch")
        switches_ok &= metrics.loc[1000, "weight_pde"] == 0.1 and metrics.loc[1001, "weight_pde"] == 1.0
    e6_files = [
        root / "results/metrics/e6_fixed_vs_phased.json",
        root / "results/metrics/e6_fixed_vs_phased_convergence.csv",
        root / "results/metrics/e6_fixed_vs_phased_convergence.png",
        root / "results/metrics/e6_loss_gradient_audit.json",
        root / "results/metrics/e6_loss_gradient_audit.png",
    ]
    check("E6 weight schedule, convergence and gradients", switches_ok and all(path.is_file() for path in e6_files), str(e6_files))

    sensitivity = json.loads((root / "results/metrics/initial_k_sensitivity_seed42.json").read_text(encoding="utf-8"))
    check(
        "initial-k sensitivity",
        sensitivity["run_count"] == 3
        and sensitivity["sensor_archives_identical"]
        and sensitivity["all_recovery_within_5_percent"],
        "results/metrics/initial_k_sensitivity_seed42.json/.csv/.png",
    )

    failure_figure = root / "results/pinn_inverse_k_20260814-155510/figures/inverse_k_curve.png"
    check("real failure case and figure", failure_figure.is_file() and (root / "FAILURE_CASES.md").is_file(), str(failure_figure))

    final_environment = root / "results/pinn_forward_smoke_20260814-193205/environment.txt"
    environment_text = final_environment.read_text(encoding="utf-8") if final_environment.exists() else ""
    check(
        "environment versions and real Git commit",
        final_environment.is_file()
        and "git_commit=95c53e3ce21a83c1f909f4e74a00febf2166f08f" in environment_text
        and "numpy=" in environment_text
        and "psutil=" in environment_text,
        str(final_environment),
    )

    figures = [
        root / "results/figures/ablation_sensor_count.png",
        root / "results/figures/ablation_noise_level.png",
        root / "results/metrics/initial_k_sensitivity_seed42.png",
    ]
    check("aggregate report figures", all(path.is_file() for path in figures), str(figures))

    output = root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "check_count": len(checks),
        "passed_count": sum(item["passed"] for item in checks),
        "failed_count": sum(not item["passed"] for item in checks),
        "checks": checks,
        "historical_git_limitation": "Formal runs before 19:32 recorded not-a-git-repository; artifacts are preserved and not rewritten.",
    }
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if payload["failed_count"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
