from __future__ import annotations

import argparse
import copy
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.fdm_solver import solve_fdm
from src.utils import environment_record, load_config, make_run_dir, save_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an FDM grid/time-step convergence check")
    parser.add_argument("--config", required=True)
    parser.add_argument("--grids", nargs="+", type=int, default=[21, 31, 41])
    parser.add_argument("--target-stability", type=float, default=0.08)
    args = parser.parse_args()
    base = load_config(args.config)
    output_config = copy.deepcopy(base)
    output_config["run_id"] = f"{base.get('run_id', 'fdm')}_fdm_convergence"
    run_dir = make_run_dir(output_config)
    save_config(output_config, run_dir / "config.yaml")
    (run_dir / "environment.txt").write_text(environment_record(), encoding="utf-8")

    rows = []
    previous = None
    problem = base["problem"]
    alpha = float(problem["k"]) / (float(problem["rho"]) * float(problem["c"]))
    for grid in args.grids:
        config = copy.deepcopy(base)
        dx = float(problem["Lx"]) / (grid - 1)
        dy = float(problem["Ly"]) / (grid - 1)
        dt_limit = args.target_stability / (alpha * (1.0 / dx**2 + 1.0 / dy**2))
        nt = math.ceil(float(problem["tf"]) / dt_limit) + 1
        config["fdm"].update({"nx": grid, "ny": grid, "nt": nt})
        result = solve_fdm(config)
        center = float(result.temperature[-1, grid // 2, grid // 2])
        relative_change = None if previous is None else abs(center - previous) / max(abs(center), 1e-15)
        rows.append(
            {
                "nx": grid,
                "ny": grid,
                "nt": nt,
                "stability_number": result.stability_number,
                "final_center_temperature": center,
                "final_max_temperature": float(result.temperature[-1].max()),
                "relative_change_from_previous": relative_change,
            }
        )
        previous = center

    with (run_dir / "grid_convergence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    axis.plot([row["nx"] for row in rows], [row["final_center_temperature"] for row in rows], marker="o")
    axis.set_xlabel("nx = ny")
    axis.set_ylabel("final center temperature")
    axis.grid(True, alpha=0.3)
    fig.savefig(run_dir / "figures" / "grid_convergence.png", dpi=180)
    plt.close(fig)
    (run_dir / "train.log").write_text(
        "\n".join(str(row) for row in rows) + "\n", encoding="utf-8"
    )
    print(run_dir)


if __name__ == "__main__":
    main()
