from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.experiment_utils import loss_weights_for_epoch
from src.losses import forward_loss_components
from src.pinn_model import build_mlp
from src.sampling import sample_training_points
from src.utils import load_config


def gradient_l2_norm(loss, parameters, retain_graph: bool = True) -> float:
    if not loss.requires_grad:
        return 0.0
    gradients = torch.autograd.grad(
        loss,
        tuple(parameters),
        retain_graph=retain_graph,
        allow_unused=True,
    )
    squared = sum(float(torch.sum(gradient.detach() ** 2).cpu()) for gradient in gradients if gradient is not None)
    return float(np.sqrt(squared))


def analyze_run(run_dir: Path) -> list[dict]:
    config = load_config(run_dir / "config.yaml")
    dtype = torch.float64 if config.get("dtype") == "float64" else torch.float32
    device = torch.device("cpu")
    model = build_mlp(config["network"], config["problem"]).to(device=device, dtype=dtype)
    checkpoint = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    epoch = int(checkpoint["epoch"])
    points = sample_training_points(
        config["problem"], config["sampling"], device, dtype, int(config["seed"])
    )
    weights = loss_weights_for_epoch(config["training"], epoch)
    components = forward_loss_components(model, points, config["problem"], weights)
    parameters = tuple(model.parameters())
    protocol = "phased" if config["training"].get("loss_weight_schedule") else "fixed"
    rows = []
    for name in ("pde", "ic", "bc", "data"):
        raw_norm = gradient_l2_norm(components[name], parameters)
        weight = float(weights.get(name, 0.0))
        rows.append(
            {
                "run_id": run_dir.name,
                "protocol": protocol,
                "seed": int(config["seed"]),
                "checkpoint_epoch": epoch,
                "component": name,
                "loss": float(components[name].detach().cpu()),
                "weight": weight,
                "gradient_l2_norm": raw_norm,
                "weighted_gradient_l2_norm": abs(weight) * raw_norm,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit component gradient norms at best checkpoints")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, help="Output prefix")
    args = parser.parse_args()

    rows = []
    for run in args.runs:
        rows.extend(analyze_run(Path(run)))
    frame = pd.DataFrame(rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(f"{output}.csv", index=False)

    grouped = (
        frame.groupby(["protocol", "component"], sort=True)
        .agg(
            run_count=("run_id", "count"),
            loss_mean=("loss", "mean"),
            loss_std=("loss", "std"),
            gradient_norm_mean=("gradient_l2_norm", "mean"),
            gradient_norm_std=("gradient_l2_norm", "std"),
            weighted_gradient_norm_mean=("weighted_gradient_l2_norm", "mean"),
            weighted_gradient_norm_std=("weighted_gradient_l2_norm", "std"),
        )
        .reset_index()
    )
    payload = {
        "checkpoint": "best",
        "point_protocol": "training points regenerated from saved config and seed",
        "run_count": frame["run_id"].nunique(),
        "runs": sorted(frame["run_id"].unique().tolist()),
        "groups": grouped.to_dict(orient="records"),
    }
    Path(f"{output}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    active = grouped[grouped["component"] != "data"]
    protocols = sorted(active["protocol"].unique())
    components = ["pde", "ic", "bc"]
    x = np.arange(len(components))
    width = 0.8 / len(protocols)
    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for index, protocol in enumerate(protocols):
        subset = active[active["protocol"] == protocol].set_index("component").reindex(components)
        offset = (index - (len(protocols) - 1) / 2) * width
        axis.bar(
            x + offset,
            subset["weighted_gradient_norm_mean"],
            width,
            yerr=subset["weighted_gradient_norm_std"].fillna(0.0),
            capsize=4,
            label=protocol,
        )
    axis.set_xticks(x, components)
    axis.set_yscale("log")
    axis.set_ylabel("weighted component gradient L2 norm")
    axis.set_xlabel("loss component at best checkpoint")
    axis.grid(True, axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(f"{output}.png", dpi=180, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    print(f"{output}.csv")
    print(f"{output}.json")


if __name__ == "__main__":
    main()
