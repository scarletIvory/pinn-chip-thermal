from __future__ import annotations

import csv
import time
from pathlib import Path

from .evaluate import predict_on_fdm_grid, regression_metrics
from .fdm_solver import save_fdm, solve_fdm
from .losses import mse
from .pinn_model import build_mlp
from .plotting import plot_field_triptych, plot_losses
from .sampling import fixed_sensor_data
from .train_forward import _torch_setup
from .utils import environment_record, load_config, make_run_dir, save_config, set_seed, write_json


def train_mlp_baseline(config_or_path) -> Path:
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
    sensor_np, temperature_np = fixed_sensor_data(
        fdm, int(config["sampling"]["Ndata"]), float(config["sampling"].get("noise_level", 0.0)), seed
    )
    import numpy as np

    np.savez_compressed(
        run_dir / "sensor_data.npz", points=sensor_np, temperature=temperature_np
    )
    sensor_points = torch.as_tensor(sensor_np, device=device, dtype=dtype)
    sensor_temperature = torch.as_tensor(temperature_np, device=device, dtype=dtype)
    model = build_mlp(config["network"], config["problem"]).to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["lr"]))
    epochs = int(config["training"]["epochs"])
    eval_interval = int(config["training"].get("eval_interval", epochs))
    log_interval = int(config["training"].get("log_interval", 50))
    records = []
    best = float("inf")
    best_metrics = None
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        data_loss = mse(model(sensor_points), sensor_temperature)
        data_loss.backward()
        optimizer.step()
        value = float(data_loss.detach().cpu())
        row = {"epoch": epoch, "total": value, "data": value, "pde": 0.0, "ic": 0.0, "bc": 0.0}
        if epoch == 1 or epoch % eval_interval == 0 or epoch == epochs:
            prediction = predict_on_fdm_grid(model, fdm, device, dtype)
            metrics = regression_metrics(fdm.temperature, prediction, fdm.x, fdm.y)
            row.update(metrics)
            if metrics["relative_l2"] < best:
                best = metrics["relative_l2"]
                best_metrics = metrics
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "metrics": metrics}, run_dir / "checkpoint_best.pt")
        records.append(row)
        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            message = f"epoch={epoch} data={value:.6e}"
            print(message)
            log_handle.write(message + "\n")

    elapsed = time.perf_counter() - started
    prediction = predict_on_fdm_grid(model, fdm, device, dtype)
    final_metrics = regression_metrics(fdm.temperature, prediction, fdm.x, fdm.y)
    final_metrics.update({"training_seconds": elapsed, "stability_number": fdm.stability_number, "seed": seed})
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
    log_handle.write(f"completed training_seconds={elapsed:.3f} relative_l2={final_metrics['relative_l2']:.6e}\n")
    log_handle.close()
    return run_dir
