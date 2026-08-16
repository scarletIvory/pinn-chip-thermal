from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and summarize a frozen inverse experiment group")
    parser.add_argument("--group", required=True, choices=["h-only", "k+h"])
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--field-threshold", type=float, default=0.05)
    parser.add_argument("--k-threshold", type=float, default=5.0)
    parser.add_argument("--h-threshold", type=float, default=10.0)
    args = parser.parse_args()

    rows: list[dict] = []
    for run_value in args.runs:
        run_dir = Path(run_value)
        summary_path = run_dir / "summary.json"
        sensor_path = run_dir / "sensor_data.npz"
        metrics_path = run_dir / "metrics.csv"
        checkpoint_path = run_dir / "checkpoint_best.pt"
        required = [summary_path, sensor_path, metrics_path, checkpoint_path]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete run {run_dir}: {missing}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        best = summary["best"]
        seed = int(summary["final"]["seed"])
        passed = (
            float(best["relative_l2"]) <= args.field_threshold
            and float(best["h_relative_error_percent"]) <= args.h_threshold
        )
        if args.group == "k+h":
            passed = passed and float(best["k_relative_error_percent"]) <= args.k_threshold
        rows.append({"run_id": run_dir.name, "run_dir": str(run_dir), "seed": seed, "passed": passed, **best})

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).sort_values("seed")
    frame.to_csv(f"{output}.csv", index=False)
    numeric = frame.select_dtypes(include="number")
    report = {
        "group": args.group,
        "section": "best",
        "run_count": len(frame),
        "success_count": int(frame["passed"].sum()),
        "failure_count": int((~frame["passed"]).sum()),
        "thresholds": {
            "relative_l2": args.field_threshold,
            "k_relative_error_percent": args.k_threshold if args.group == "k+h" else None,
            "h_relative_error_percent": args.h_threshold,
        },
        "mean": numeric.mean().to_dict(),
        "sample_std": numeric.std(ddof=1).fillna(0.0).to_dict(),
        "runs": frame[["run_id", "seed", "passed"]].to_dict(orient="records"),
    }
    Path(f"{output}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    parameters = ["h"] if args.group == "h-only" else ["k", "h"]
    figure, axes = plt.subplots(len(parameters), 1, figsize=(8, 4 * len(parameters)), squeeze=False, constrained_layout=True)
    for axis, parameter in zip(axes[:, 0], parameters):
        for row in rows:
            history = pd.read_csv(Path(row["run_dir"]) / "metrics.csv")
            axis.plot(history["epoch"], history[parameter], label=f"seed {row['seed']}")
        true_value = float(frame[f"true_{parameter}"].iloc[0])
        axis.axhline(true_value, color="black", linestyle="--", label=f"true {parameter}")
        axis.set_xlabel("epoch")
        axis.set_ylabel(parameter)
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)
    figure.savefig(f"{output}_trajectories.png", dpi=180)
    plt.close(figure)
    print(f"{output}.csv")
    print(f"{output}.json")


if __name__ == "__main__":
    main()
