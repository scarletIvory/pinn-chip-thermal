from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from .evaluate import predict_on_fdm_grid, regression_metrics
from .experiment_utils import PeakRSSMonitor, loss_weights_for_epoch, timed_call
from .fdm_solver import save_fdm, solve_fdm
from .losses import forward_loss_components
from .pinn_model import build_mlp
from .plotting import plot_field_triptych, plot_losses
from .sampling import fixed_sensor_data, sample_training_points
from .utils import environment_record, load_config, make_run_dir, save_config, set_seed, write_json


def _torch_setup(config):
    import torch

    dtype = torch.float64 if config.get("dtype") == "float64" else torch.float32
    torch.set_default_dtype(dtype)
    requested = config.get("device", "auto")
    device = torch.device("cuda" if requested == "auto" and torch.cuda.is_available() else requested if requested != "auto" else "cpu")
    return device, dtype


def train_forward(config_or_path) -> Path:
    import torch

    config = load_config(config_or_path) if not isinstance(config_or_path, dict) else config_or_path
    seed = int(config["seed"])
    set_seed(seed)
    device, dtype = _torch_setup(config)
    run_dir = make_run_dir(config)
    save_config(config, run_dir / "config.yaml")
    (run_dir / "environment.txt").write_text(environment_record(), encoding="utf-8")
    log_handle = (run_dir / "train.log").open("w", encoding="utf-8", buffering=1)

    fdm = solve_fdm(config)
    save_fdm(fdm, run_dir / "reference_fdm.npz")
    sensors = None
    if int(config["sampling"].get("Ndata", 0)) > 0:
        sensor_np, temperature_np = fixed_sensor_data(
            fdm,
            int(config["sampling"]["Ndata"]),
            float(config["sampling"].get("noise_level", 0.0)),
            seed,
            str(config["sampling"].get("sensor_layout", "fixed_uniform")),
        )
        np.savez_compressed(
            run_dir / "sensor_data.npz", points=sensor_np, temperature=temperature_np
        )
        sensors = (
            torch.as_tensor(sensor_np, device=device, dtype=dtype),
            torch.as_tensor(temperature_np, device=device, dtype=dtype),
        )
    model = build_mlp(config["network"], config["problem"]).to(device=device, dtype=dtype)
    points = sample_training_points(config["problem"], config["sampling"], device, dtype, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["lr"]))
    epochs = int(config["training"]["epochs"])
    eval_interval = int(config["training"].get("eval_interval", epochs))
    log_interval = int(config["training"].get("log_interval", 50))
    records: list[dict] = []
    best = float("inf")
    best_metrics = None
    started = time.perf_counter()
    memory_monitor = PeakRSSMonitor()
    memory_monitor.start()
    resample_interval = int(config["training"].get("resample_interval", 0))

    for epoch in range(1, epochs + 1):
        if resample_interval > 0 and epoch > 1 and (epoch - 1) % resample_interval == 0:
            points = sample_training_points(
                config["problem"], config["sampling"], device, dtype, seed + epoch
            )
        model.train()
        optimizer.zero_grad(set_to_none=True)
        weights = loss_weights_for_epoch(config["training"], epoch)
        components = forward_loss_components(model, points, config["problem"], weights, sensors)
        components["total"].backward()
        optimizer.step()
        row = {
            "epoch": epoch,
            **{name: float(value.detach().cpu()) for name, value in components.items()},
            **{f"weight_{name}": value for name, value in weights.items()},
        }
        if epoch == 1 or epoch % eval_interval == 0 or epoch == epochs:
            prediction = predict_on_fdm_grid(model, fdm, device, dtype)
            metrics = regression_metrics(fdm.temperature, prediction, fdm.x, fdm.y)
            row.update(metrics)
            if metrics["relative_l2"] < best:
                best = metrics["relative_l2"]
                best_metrics = {**metrics, "epoch": epoch}
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "metrics": best_metrics}, run_dir / "checkpoint_best.pt")
        records.append(row)
        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            message = f"epoch={epoch} total={row['total']:.6e} pde={row['pde']:.6e} ic={row['ic']:.6e} bc={row['bc']:.6e}"
            print(message)
            log_handle.write(message + "\n")

    elapsed = time.perf_counter() - started
    peak_memory_mb = memory_monitor.stop()
    synchronize = torch.cuda.synchronize if device.type == "cuda" else None
    prediction, inference_seconds = timed_call(
        predict_on_fdm_grid, model, fdm, device, dtype, synchronize=synchronize
    )
    final_metrics = regression_metrics(fdm.temperature, prediction, fdm.x, fdm.y)
    final_metrics.update({f"final_{key}_loss": records[-1][key] for key in ("pde", "ic", "bc", "data")})
    final_metrics.update(
        {
            "training_seconds": elapsed,
            "training_peak_rss_mb": peak_memory_mb,
            "inference_seconds": inference_seconds,
            "inference_microseconds_per_point": inference_seconds / fdm.temperature.size * 1e6,
            "stability_number": fdm.stability_number,
            "seed": seed,
        }
    )
    torch.save({"model_state": model.state_dict(), "epoch": epochs, "metrics": final_metrics}, run_dir / "checkpoint_last.pt")
    columns = sorted({key for row in records for key in row})
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    write_json({"final": final_metrics, "best": best_metrics}, run_dir / "summary.json")
    plot_losses(records, run_dir / "figures" / "loss_components.png")
    for index in sorted({0, len(fdm.t) // 2, len(fdm.t) - 1}):
        plot_field_triptych(
            fdm.temperature[index], prediction[index], fdm.x, fdm.y, float(fdm.t[index]),
            run_dir / "figures" / f"field_triptych_t{index:04d}.png",
        )
    best_checkpoint = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"])
    best_prediction = predict_on_fdm_grid(model, fdm, device, dtype)
    for index in sorted({0, len(fdm.t) // 2, len(fdm.t) - 1}):
        plot_field_triptych(
            fdm.temperature[index], best_prediction[index], fdm.x, fdm.y, float(fdm.t[index]),
            run_dir / "figures" / f"field_triptych_best_t{index:04d}.png",
        )
    log_handle.write(f"completed training_seconds={elapsed:.3f} relative_l2={final_metrics['relative_l2']:.6e}\n")
    log_handle.close()
    return run_dir
