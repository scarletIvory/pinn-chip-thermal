from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.fdm_solver import FDMResult
from src.sampling import fixed_sensor_data
from src.utils import load_config


def load_or_regenerate(run_dir: Path):
    sensor_path = run_dir / "sensor_data.npz"
    if sensor_path.exists():
        archive = np.load(sensor_path)
        point_key = "points" if "points" in archive else "all_points"
        temperature_key = "temperature" if "temperature" in archive else "all_temperature"
        return archive[point_key], archive[temperature_key], "saved"
    config = load_config(run_dir / "config.yaml")
    reference = np.load(run_dir / "reference_fdm.npz")
    result = FDMResult(
        reference["temperature"], reference["x"], reference["y"], reference["t"],
        float(reference["stability_number"]),
    )
    points, temperatures = fixed_sensor_data(
        result,
        int(config["sampling"]["Ndata"]),
        float(config["sampling"].get("noise_level", 0.0)),
        int(config["seed"]),
    )
    return points, temperatures, "regenerated_from_saved_config_and_fdm"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prove PINN and MLP used identical sensor observations")
    parser.add_argument("--pinn-runs", nargs="+", required=True)
    parser.add_argument("--mlp-runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if len(args.pinn_runs) != len(args.mlp_runs):
        raise SystemExit("PINN and MLP run lists must have equal length")
    rows = []
    for pinn_value, mlp_value in zip(args.pinn_runs, args.mlp_runs):
        pinn_dir, mlp_dir = Path(pinn_value), Path(mlp_value)
        pinn_points, pinn_temperature, pinn_source = load_or_regenerate(pinn_dir)
        mlp_points, mlp_temperature, mlp_source = load_or_regenerate(mlp_dir)
        same_shape = pinn_points.shape == mlp_points.shape and pinn_temperature.shape == mlp_temperature.shape
        coordinate_difference = float(np.max(np.abs(pinn_points - mlp_points))) if same_shape else float("inf")
        temperature_difference = float(np.max(np.abs(pinn_temperature - mlp_temperature))) if same_shape else float("inf")
        rows.append(
            {
                "pinn_run": pinn_dir.name,
                "mlp_run": mlp_dir.name,
                "pinn_source": pinn_source,
                "mlp_source": mlp_source,
                "same_shape": same_shape,
                "max_coordinate_difference": coordinate_difference,
                "max_temperature_difference": temperature_difference,
                "identical": same_shape and coordinate_difference == 0.0 and temperature_difference == 0.0,
            }
        )
    result = {"all_identical": all(row["identical"] for row in rows), "pairs": rows}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["all_identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

