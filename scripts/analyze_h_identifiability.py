from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fdm_solver import solve_fdm
from src.sampling import fixed_sensor_data
from src.utils import load_config


def set_shared_h(problem: dict, value: float) -> None:
    for spec in problem["boundary"].values():
        if spec["type"] == "robin":
            spec["h"] = value


def stable_nt(problem: dict, grid: int, target_stability: float, maximum_k: float) -> int:
    dx = float(problem["Lx"]) / (grid - 1)
    dy = float(problem["Ly"]) / (grid - 1)
    alpha = maximum_k / (float(problem["rho"]) * float(problem["c"]))
    dt = target_stability / (alpha * (1.0 / dx**2 + 1.0 / dy**2))
    return math.ceil(float(problem["tf"]) / dt) + 1


def observations(config: dict, layout: str) -> np.ndarray:
    result = solve_fdm(config)
    _, values = fixed_sensor_data(
        result,
        int(config["sampling"]["Ndata"]),
        0.0,
        314159,
        layout=layout,
    )
    return values[:, 0]


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen k/h observation identifiability with FDM sensitivities")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/metrics/h_identifiability_screen")
    parser.add_argument("--times", nargs="+", type=float, default=[0.1, 0.5])
    parser.add_argument("--sensor-counts", nargs="+", type=int)
    args = parser.parse_args()

    base = load_config(args.config)
    true_k = float(base["problem"]["k"])
    true_h = float(
        next(spec["h"] for spec in base["problem"]["boundary"].values() if spec["type"] == "robin")
    )
    epsilon = 0.05
    rows = []
    sensor_counts = args.sensor_counts or [int(base["sampling"]["Ndata"])]
    for tf in args.times:
        for sensor_count in sensor_counts:
            for layout in ("fixed_uniform", "boundary_aware", "boundary_inclusive"):
                config = copy.deepcopy(base)
                config["problem"]["tf"] = tf
                config["sampling"]["Ndata"] = sensor_count
                grid = int(config["fdm"]["nx"])
                config["fdm"]["nt"] = stable_nt(config["problem"], grid, 0.08, true_k * (1.0 + epsilon))
                variants = {}
                for label, k_factor, h_factor in (
                    ("base", 1.0, 1.0),
                    ("k_minus", 1.0 - epsilon, 1.0),
                    ("k_plus", 1.0 + epsilon, 1.0),
                    ("h_minus", 1.0, 1.0 - epsilon),
                    ("h_plus", 1.0, 1.0 + epsilon),
                ):
                    candidate = copy.deepcopy(config)
                    candidate["problem"]["k"] = true_k * k_factor
                    set_shared_h(candidate["problem"], true_h * h_factor)
                    variants[label] = observations(candidate, layout)
                dlogk = (variants["k_plus"] - variants["k_minus"]) / (2.0 * epsilon)
                dlogh = (variants["h_plus"] - variants["h_minus"]) / (2.0 * epsilon)
                jacobian = np.column_stack([dlogk, dlogh])
                singular = np.linalg.svd(jacobian, compute_uv=False)
                denominator = max(float(np.linalg.norm(dlogk) * np.linalg.norm(dlogh)), np.finfo(float).tiny)
                cosine = abs(float(np.dot(dlogk, dlogh))) / denominator
                rows.append(
                    {
                        "tf": tf,
                        "layout": layout,
                        "sensor_count": int(config["sampling"]["Ndata"]),
                        "observation_count": len(variants["base"]),
                        "nt": int(config["fdm"]["nt"]),
                        "k_log_sensitivity_l2": float(np.linalg.norm(dlogk)),
                        "h_log_sensitivity_l2": float(np.linalg.norm(dlogh)),
                        "sensitivity_cosine_abs": cosine,
                        "smallest_singular_value": float(singular[-1]),
                        "condition_number": float(singular[0] / max(singular[-1], np.finfo(float).tiny)),
                    }
                )

    frame = pd.DataFrame(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(f"{output}.csv", index=False)
    best = frame.sort_values(["smallest_singular_value", "condition_number"], ascending=[False, True]).iloc[0]
    payload = {
        "selection_rule": "maximize smallest singular value; use condition number and cosine as diagnostics",
        "development_only": True,
        "recommended": best.to_dict(),
        "protocols": frame.to_dict(orient="records"),
    }
    Path(f"{output}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    labels = [f"t={row.tf:g}\n{row.layout}" for row in frame.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].bar(labels, frame["smallest_singular_value"])
    axes[0].set_ylabel("smallest singular value")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(labels, frame["condition_number"])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("condition number (lower is better)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.savefig(f"{output}.png", dpi=180)
    plt.close(fig)
    print(frame.to_string(index=False))
    print(f"recommended tf={best['tf']} layout={best['layout']}")


if __name__ == "__main__":
    main()
