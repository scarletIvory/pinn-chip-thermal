from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml


def protocol_signature(config: dict) -> dict:
    return {
        key: config[key]
        for key in ("seed", "device", "dtype", "problem", "fdm", "sampling", "network", "training")
    }


def sensor_max_difference(reference: Path, candidate: Path) -> dict[str, float]:
    with np.load(reference) as left, np.load(candidate) as right:
        if set(left.files) != set(right.files):
            raise ValueError("Sensor archives have different fields")
        return {key: float(np.max(np.abs(left[key] - right[key]))) for key in left.files}


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a controlled initial-k sensitivity experiment")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, help="Output prefix")
    args = parser.parse_args()
    run_dirs = [Path(value) for value in args.runs]

    configs = [yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8")) for run in run_dirs]
    signature = protocol_signature(configs[0])
    if any(protocol_signature(config) != signature for config in configs[1:]):
        raise ValueError("Runs differ in fields other than initial_k/run metadata")
    sensor_differences = {
        run_dirs[index].name: sensor_max_difference(
            run_dirs[0] / "sensor_data.npz", run_dirs[index] / "sensor_data.npz"
        )
        for index in range(1, len(run_dirs))
    }
    if any(value != 0.0 for differences in sensor_differences.values() for value in differences.values()):
        raise ValueError("Sensor observations differ across initial-k runs")

    rows = []
    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for run, config in zip(run_dirs, configs):
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        best = summary["best"]
        final = summary["final"]
        initial_k = float(config["inverse"]["initial_k"])
        rows.append(
            {
                "run_id": run.name,
                "seed": int(config["seed"]),
                "initial_k": initial_k,
                "best_epoch": int(best["epoch"]),
                "estimated_k": float(best["k"]),
                "k_relative_error_percent": float(best["k_relative_error_percent"]),
                "validation_data_loss": float(best["validation_data_loss"]),
                "relative_l2": float(best["relative_l2"]),
                "training_seconds": float(final["training_seconds"]),
                "training_peak_rss_mb": final.get("training_peak_rss_mb"),
                "inference_seconds": final.get("inference_seconds"),
            }
        )
        trajectory = pd.read_csv(run / "metrics.csv")
        axis.plot(trajectory["epoch"], trajectory["k"], label=f"initial k={initial_k:g}")

    frame = pd.DataFrame(rows).sort_values("initial_k")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(f"{output}.csv", index=False)
    payload = {
        "experiment": "initial_k_sensitivity",
        "selection_metric": "validation_data_loss",
        "true_k_used_for_selection": False,
        "run_count": len(frame),
        "seed": int(frame["seed"].iloc[0]),
        "sensor_archives_identical": True,
        "sensor_max_differences": sensor_differences,
        "all_recovery_within_5_percent": bool((frame["k_relative_error_percent"] <= 5.0).all()),
        "rows": frame.to_dict(orient="records"),
    }
    Path(f"{output}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    axis.axhline(float(configs[0]["problem"]["k"]), color="black", linestyle="--", label="true k")
    axis.set_xlabel("epoch")
    axis.set_ylabel("estimated thermal conductivity k")
    axis.grid(True, alpha=0.25)
    axis.legend()
    figure.savefig(f"{output}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(f"{output}.csv")
    print(f"{output}.json")


if __name__ == "__main__":
    main()
