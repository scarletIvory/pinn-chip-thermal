from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fdm_solver import save_fdm, solve_fdm
from src.plotting import plot_fdm_slices
from src.utils import environment_record, load_config, make_run_dir, save_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run explicit FDM reference solver")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = make_run_dir(config)
    save_config(config, run_dir / "config.yaml")
    (run_dir / "environment.txt").write_text(environment_record(), encoding="utf-8")
    result = solve_fdm(config)
    save_fdm(result, run_dir / "reference_fdm.npz")
    plot_fdm_slices(result, run_dir / "figures" / "fdm_time_slices.png")
    summary = {
        "shape": list(result.temperature.shape),
        "stability_number": result.stability_number,
        "temperature_min": float(result.temperature.min()),
        "temperature_max": float(result.temperature.max()),
    }
    write_json(summary, run_dir / "summary.json")
    (run_dir / "train.log").write_text(
        "FDM completed\n" + "\n".join(f"{key}={value}" for key, value in summary.items()) + "\n",
        encoding="utf-8",
    )
    print(run_dir)


if __name__ == "__main__":
    main()

