from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def artifact_path(prefix: Path, extension: str) -> Path:
    """Append an artifact extension without treating dots in the prefix as suffixes."""
    return Path(f"{prefix}{extension}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize an explicit, auditable set of run directories")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--section", choices=["best", "final"], default="best")
    parser.add_argument("--failure-metric")
    parser.add_argument("--failure-threshold", type=float)
    args = parser.parse_args()
    rows = []
    failures = []
    for run_value in args.runs:
        run_dir = Path(run_value)
        try:
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            row = {"run_id": run_dir.name, **summary[args.section]}
            rows.append(row)
        except Exception as error:
            failures.append({"run_id": run_dir.name, "error": repr(error)})
    if not rows:
        raise SystemExit("No successful run summaries")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    csv_path = artifact_path(output, ".csv")
    json_path = artifact_path(output, ".json")
    frame.to_csv(csv_path, index=False)
    numeric = frame.select_dtypes(include="number")
    statistics = {
        "run_count": len(rows),
        "failure_count": len(failures),
        "section": args.section,
        "runs": [row["run_id"] for row in rows],
        "mean": numeric.mean().to_dict(),
        "std": numeric.std(ddof=1).fillna(0.0).to_dict(),
        "failures": failures,
    }
    if args.failure_metric and args.failure_threshold is not None:
        values = frame[args.failure_metric]
        statistics["acceptance"] = {
            "metric": args.failure_metric,
            "maximum": args.failure_threshold,
            "recovery_success_count": int((values <= args.failure_threshold).sum()),
            "recovery_failure_count": int((values > args.failure_threshold).sum()),
        }
    json_path.write_text(
        json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if "k" in frame.columns:
        fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        for run_value in args.runs:
            run_dir = Path(run_value)
            metrics_path = run_dir / "metrics.csv"
            if metrics_path.exists():
                history = pd.read_csv(metrics_path)
                axis.plot(history["epoch"], history["k"], label=run_dir.name)
        true_k = float(frame["true_k"].iloc[0]) if "true_k" in frame else 0.1
        axis.axhline(true_k, color="black", linestyle="--", label="true k")
        axis.set_xlabel("epoch")
        axis.set_ylabel("thermal conductivity k")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=7)
        fig.savefig(artifact_path(output, "_trajectories.png"), dpi=180)
        plt.close(fig)
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    main()
