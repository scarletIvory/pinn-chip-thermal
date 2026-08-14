from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def load_manifest_results(manifest_path: Path, section: str, threshold: float) -> pd.DataFrame:
    manifest = pd.read_csv(manifest_path)
    required = {"sensor_count", "noise_level", "seed", "status", "run_dir"}
    missing_columns = required.difference(manifest.columns)
    if missing_columns:
        raise ValueError(f"Manifest missing columns: {sorted(missing_columns)}")
    incomplete = manifest[manifest["status"] != "complete"]
    if not incomplete.empty:
        raise ValueError(f"Manifest has {len(incomplete)} incomplete runs")

    rows: list[dict] = []
    for record in manifest.to_dict(orient="records"):
        run_dir = Path(str(record["run_dir"]))
        summary_path = run_dir / "summary.json"
        sensor_path = run_dir / "sensor_data.npz"
        if not summary_path.exists() or not sensor_path.exists():
            raise FileNotFoundError(f"Incomplete run artifacts: {run_dir}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if section not in summary:
            raise KeyError(f"{summary_path} has no '{section}' section")
        metrics = summary[section]
        k_error = float(metrics["k_relative_error_percent"])
        rows.append(
            {
                "run_id": run_dir.name,
                "run_dir": str(run_dir),
                "sensor_count": int(record["sensor_count"]),
                "noise_level": float(record["noise_level"]),
                "seed": int(record["seed"]),
                **metrics,
                "recovery_success": k_error <= threshold,
            }
        )
    return pd.DataFrame(rows)


def summarize_axis(frame: pd.DataFrame, factor: str) -> pd.DataFrame:
    rows = []
    for value, group in frame.groupby(factor, sort=True):
        rows.append(
            {
                factor: value,
                "run_count": len(group),
                "k_error_mean_percent": group["k_relative_error_percent"].mean(),
                "k_error_std_percent": group["k_relative_error_percent"].std(ddof=1),
                "relative_l2_mean": group["relative_l2"].mean(),
                "relative_l2_std": group["relative_l2"].std(ddof=1),
                "recovery_success_count": int(group["recovery_success"].sum()),
                "recovery_failure_count": int((~group["recovery_success"]).sum()),
                "recovery_success_rate": float(group["recovery_success"].mean()),
                "technical_failure_count": 0,
            }
        )
    return pd.DataFrame(rows)


def plot_axis(summary: pd.DataFrame, factor: str, xlabel: str, output: Path) -> None:
    x = summary[factor].to_numpy()
    figure, error_axis = plt.subplots(figsize=(8.2, 5.0), constrained_layout=True)
    error_axis.errorbar(
        x,
        summary["k_error_mean_percent"],
        yerr=summary["k_error_std_percent"].fillna(0.0),
        marker="o",
        capsize=5,
        color="#1769aa",
        label="k relative error (mean ± sample std)",
    )
    error_axis.axhline(5.0, color="#c62828", linestyle="--", linewidth=1.2, label="5% acceptance")
    error_axis.set_xlabel(xlabel)
    error_axis.xaxis.set_label_coords(0.5, -0.10)
    error_axis.set_ylabel("k relative error (%)")
    error_axis.grid(True, alpha=0.25)

    success_axis = error_axis.twinx()
    success_axis.plot(
        x,
        summary["recovery_success_rate"] * 100.0,
        marker="s",
        linestyle=":",
        color="#2e7d32",
        label="recovery success rate",
    )
    success_axis.set_ylabel("recovery success rate (%)")
    success_axis.yaxis.set_label_coords(1.10, 0.5)
    success_axis.set_ylim(-5, 105)
    success_axis.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    success_axis.tick_params(axis="y", labelright=True, colors="#2e7d32")
    handles_a, labels_a = error_axis.get_legend_handles_labels()
    handles_b, labels_b = success_axis.get_legend_handles_labels()
    error_axis.legend(handles_a + handles_b, labels_a + labels_b, fontsize=8, loc="best")
    figure.savefig(output, dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build strict one-factor ablation tables and figures")
    parser.add_argument("--results", default="results")
    parser.add_argument("--manifest", help="Defaults to <results>/ablation_manifest.csv")
    parser.add_argument("--section", choices=["best", "final"], default="best")
    parser.add_argument("--baseline-sensor-count", type=int, default=16)
    parser.add_argument("--baseline-noise-level", type=float, default=0.0)
    parser.add_argument("--failure-threshold", type=float, default=5.0)
    args = parser.parse_args()

    root = Path(args.results)
    manifest_path = Path(args.manifest) if args.manifest else root / "ablation_manifest.csv"
    frame = load_manifest_results(manifest_path, args.section, args.failure_threshold)
    frame.to_csv(root / "experiment_summary.csv", index=False)

    sensor_runs = frame[frame["noise_level"] == args.baseline_noise_level]
    noise_runs = frame[frame["sensor_count"] == args.baseline_sensor_count]
    sensor_summary = summarize_axis(sensor_runs, "sensor_count")
    noise_summary = summarize_axis(noise_runs, "noise_level")
    sensor_summary.to_csv(root / "ablation_sensor_summary.csv", index=False)
    noise_summary.to_csv(root / "ablation_noise_summary.csv", index=False)

    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plot_axis(sensor_summary, "sensor_count", "sensor count at zero noise", figures / "ablation_sensor_count.png")
    plot_axis(noise_summary, "noise_level", "relative noise level at 16 sensors", figures / "ablation_noise_level.png")

    payload = {
        "protocol": "one_factor_at_a_time",
        "section": args.section,
        "failure_threshold_percent": args.failure_threshold,
        "manifest": str(manifest_path),
        "run_count": len(frame),
        "technical_failure_count": 0,
        "sensor_axis": sensor_summary.to_dict(orient="records"),
        "noise_axis": noise_summary.to_dict(orient="records"),
    }
    (root / "ablation_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(root / "experiment_summary.csv")
    print(root / "ablation_summary.json")


if __name__ == "__main__":
    main()
