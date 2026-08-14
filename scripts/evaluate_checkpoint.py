from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from src.evaluate import predict_on_fdm_grid, regression_metrics
from src.fdm_solver import FDMResult
from src.pinn_model import PositiveParameter, build_mlp
from src.plotting import plot_field_triptych
from src.train_forward import _torch_setup
from src.utils import load_config, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved best/last checkpoint on its FDM grid")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--checkpoint", default="checkpoint_best.pt")
    args = parser.parse_args()
    run_dir = Path(args.run_dir)
    config = load_config(run_dir / "config.yaml")
    device, dtype = _torch_setup({**config, "device": "cpu"})
    archive = np.load(run_dir / "reference_fdm.npz")
    fdm = FDMResult(
        archive["temperature"], archive["x"], archive["y"], archive["t"],
        float(archive["stability_number"]),
    )
    checkpoint = torch.load(run_dir / args.checkpoint, map_location=device, weights_only=True)
    model = build_mlp(config["network"], config["problem"])
    k_value = None
    if any(key.endswith("raw_k") or key == "raw_k" for key in checkpoint["model_state"]):
        k_value = PositiveParameter.register(
            model,
            "k",
            float(config["inverse"]["initial_k"]),
            float(config["inverse"].get("minimum_k", 1e-6)),
        )
    model = model.to(device=device, dtype=dtype)
    model.load_state_dict(checkpoint["model_state"])
    prediction = predict_on_fdm_grid(model, fdm, device, dtype)
    metrics = regression_metrics(fdm.temperature, prediction, fdm.x, fdm.y)
    metrics["epoch"] = int(checkpoint["epoch"])
    metrics["checkpoint"] = args.checkpoint
    if k_value is not None:
        estimate = float(k_value().detach().cpu())
        true_k = float(config["problem"]["k"])
        metrics.update(
            {
                "estimated_k": estimate,
                "true_k": true_k,
                "k_relative_error_percent": abs(estimate - true_k) / abs(true_k) * 100.0,
            }
        )
    stem = Path(args.checkpoint).stem
    write_json(metrics, run_dir / f"{stem}_evaluation.json")
    for index in sorted({0, len(fdm.t) // 2, len(fdm.t) - 1}):
        plot_field_triptych(
            fdm.temperature[index], prediction[index], fdm.x, fdm.y, float(fdm.t[index]),
            run_dir / "figures" / f"field_triptych_{stem}_t{index:04d}.png",
        )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

