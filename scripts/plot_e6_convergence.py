from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def aggregate_protocol(run_dirs: list[Path], protocol: str) -> pd.DataFrame:
    frames = []
    for run_dir in run_dirs:
        frame = pd.read_csv(run_dir / "metrics.csv")
        frame["run_id"] = run_dir.name
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    components = ["total", "pde", "ic", "bc"]
    rows = []
    for epoch, group in combined.groupby("epoch", sort=True):
        for component in components:
            rows.append(
                {
                    "protocol": protocol,
                    "epoch": int(epoch),
                    "component": component,
                    "mean": float(group[component].mean()),
                    "std": float(group[component].std(ddof=1)),
                    "run_count": int(group["run_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot audited fixed-vs-phased E6 convergence")
    parser.add_argument("--fixed-runs", nargs="+", required=True)
    parser.add_argument("--phased-runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, help="Output prefix")
    args = parser.parse_args()

    summary = pd.concat(
        [
            aggregate_protocol([Path(value) for value in args.fixed_runs], "fixed"),
            aggregate_protocol([Path(value) for value in args.phased_runs], "phased"),
        ],
        ignore_index=True,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(f"{output}.csv", index=False)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.90, wspace=0.16, hspace=0.20)
    colors = {"fixed": "#1769aa", "phased": "#ef6c00"}
    for axis, component in zip(axes.ravel(), ["total", "pde", "ic", "bc"]):
        component_summary = summary[summary["component"] == component]
        positive_means = component_summary.loc[component_summary["mean"] > 0.0, "mean"]
        display_floor = float(positive_means.min()) * 0.25
        display_ceiling = float((component_summary["mean"] + component_summary["std"].fillna(0.0)).max()) * 2.0
        for protocol in ("fixed", "phased"):
            subset = summary[(summary["component"] == component) & (summary["protocol"] == protocol)]
            epoch = subset["epoch"].to_numpy()
            mean = subset["mean"].rolling(window=100, min_periods=1, center=True).median().to_numpy()
            std = subset["std"].fillna(0.0).rolling(window=100, min_periods=1, center=True).median().to_numpy()
            # Raw mean/std remain in the CSV. Clip only the rendered lower band because
            # a negative mean-std value cannot be represented on a logarithmic axis.
            lower = np.maximum(mean - std, display_floor)
            axis.plot(epoch, mean, color=colors[protocol], label=protocol, linewidth=1.4)
            axis.fill_between(epoch, lower, mean + std, color=colors[protocol], alpha=0.16)
        axis.axvline(1000, color="black", linestyle=":", linewidth=1.0)
        axis.set_yscale("log")
        axis.set_ylim(display_floor, display_ceiling)
        axis.text(0.5, 0.96, component, transform=axis.transAxes, ha="center", va="top", fontweight="bold")
        axis.grid(True, alpha=0.2)
    axes[0, 0].legend()
    figure.text(0.5, 0.035, "epoch", ha="center")
    figure.text(0.018, 0.5, "loss (100-epoch rolling median of mean ± sample std)", va="center", rotation="vertical")
    figure.suptitle("E6 fixed vs phased loss convergence (vertical line: phase switch)", y=0.965)
    figure.savefig(f"{output}.png", dpi=180)
    plt.close(figure)
    print(f"{output}.csv")
    print(f"{output}.png")


if __name__ == "__main__":
    main()
