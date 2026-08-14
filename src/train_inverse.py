from __future__ import annotations

import csv
import time
from pathlib import Path

from .evaluate import predict_on_fdm_grid, regression_metrics
from .experiment_utils import PeakRSSMonitor, timed_call
from .fdm_solver import save_fdm, solve_fdm
from .losses import inverse_loss_components
from .pinn_model import PositiveParameter, build_mlp
from .plotting import plot_field_triptych, plot_inverse_k, plot_losses, plot_sensor_curves
from .sampling import fixed_sensor_data, sample_training_points, split_sensor_data
from .train_forward import _torch_setup
from .utils import environment_record, load_config, make_run_dir, save_config, set_seed, write_json


def train_inverse(config_or_path) -> Path:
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
    points = sample_training_points(config["problem"], config["sampling"], device, dtype, seed)
    sensor_np, temperature_np = fixed_sensor_data(
        fdm,
        int(config["sampling"]["Ndata"]),
        float(config["sampling"].get("noise_level", 0.0)),
        seed,
    )
    training_np, validation_np = split_sensor_data(
        sensor_np,
        temperature_np,
        float(config["sampling"].get("validation_fraction", 0.2)),
        seed,
    )
    import numpy as np

    np.savez_compressed(
        run_dir / "sensor_data.npz",
        all_points=sensor_np,
        all_temperature=temperature_np,
        train_points=training_np[0],
        train_temperature=training_np[1],
        validation_points=validation_np[0],
        validation_temperature=validation_np[1],
    )
    sensors = tuple(torch.as_tensor(value, device=device, dtype=dtype) for value in training_np)
    validation_sensors = tuple(torch.as_tensor(value, device=device, dtype=dtype) for value in validation_np)
    model = build_mlp(config["network"], config["problem"])
    k_value = PositiveParameter.register(
        model, "k", float(config["inverse"]["initial_k"]), float(config["inverse"].get("minimum_k", 1e-6))
    )
    model = model.to(device=device, dtype=dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["lr"]))
    scheduler_config = config["training"].get("scheduler", {})
    scheduler = None
    if scheduler_config.get("type") == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 5)),
            min_lr=float(scheduler_config.get("min_lr", 1e-6)),
        )
    weights = config["training"]["loss_weights"]
    epochs = int(config["training"]["epochs"])
    eval_interval = int(config["training"].get("eval_interval", epochs))
    log_interval = int(config["training"].get("log_interval", 50))
    true_k = float(config["problem"]["k"])
    records = []
    best_validation = float("inf")
    best_summary = None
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
        conductivity = k_value()
        components = inverse_loss_components(model, conductivity, points, sensors, config["problem"], weights)
        components["total"].backward()
        optimizer.step()
        estimate = float(k_value().detach().cpu())
        row = {
            "epoch": epoch,
            "k": estimate,
            "k_relative_error_percent": abs(estimate - true_k) / abs(true_k) * 100.0,
            **{name: float(value.detach().cpu()) for name, value in components.items()},
        }
        if epoch == 1 or epoch % eval_interval == 0 or epoch == epochs:
            with torch.no_grad():
                validation_data_loss = float(
                    torch.mean((model(validation_sensors[0]) - validation_sensors[1]) ** 2).detach().cpu()
                )
            row["validation_data_loss"] = validation_data_loss
            prediction = predict_on_fdm_grid(model, fdm, device, dtype)
            metrics = regression_metrics(fdm.temperature, prediction, fdm.x, fdm.y)
            row.update(metrics)
            if scheduler is not None:
                scheduler.step(validation_data_loss)
            row["learning_rate"] = float(optimizer.param_groups[0]["lr"])
            if validation_data_loss < best_validation:
                best_validation = validation_data_loss
                best_summary = dict(row)
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "metrics": best_summary}, run_dir / "checkpoint_best.pt")
        records.append(row)
        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            message = f"epoch={epoch} total={row['total']:.6e} data={row['data']:.6e} k={estimate:.8g} k_error={row['k_relative_error_percent']:.3f}%"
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
    final_k = float(k_value().detach().cpu())
    final_metrics.update(
        {
            "estimated_k": final_k,
            "true_k": true_k,
            "k_relative_error_percent": abs(final_k - true_k) / abs(true_k) * 100.0,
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
    write_json({"final": final_metrics, "best": best_summary}, run_dir / "summary.json")
    plot_losses(records, run_dir / "figures" / "loss_components.png")
    plot_inverse_k(records, true_k, run_dir / "figures" / "inverse_k_curve.png")
    plot_sensor_curves(sensor_np, temperature_np, model, device, dtype, run_dir / "figures" / "sensor_curves.png")
    for index in sorted({0, len(fdm.t) // 2, len(fdm.t) - 1}):
        plot_field_triptych(
            fdm.temperature[index], prediction[index], fdm.x, fdm.y, float(fdm.t[index]),
            run_dir / "figures" / f"field_triptych_t{index:04d}.png",
        )
    log_handle.write(f"completed training_seconds={elapsed:.3f} estimated_k={final_k:.8g}\n")
    log_handle.close()
    return run_dir
