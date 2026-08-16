from __future__ import annotations

import csv
import time
from pathlib import Path

from .evaluate import predict_on_fdm_grid, regression_metrics
from .experiment_utils import PeakRSSMonitor, timed_call
from .fdm_solver import save_fdm, solve_fdm
from .losses import inverse_loss_components
from .pinn_model import PositiveParameter, build_mlp
from .plotting import (
    plot_field_triptych,
    plot_inverse_k,
    plot_inverse_parameters,
    plot_losses,
    plot_sensor_curves,
)
from .sampling import fixed_sensor_data, sample_training_points, split_sensor_data
from .train_forward import _torch_setup
from .utils import environment_record, load_config, make_run_dir, save_config, set_seed, write_json


def _shared_robin_h(problem: dict) -> float | None:
    values = {
        float(spec["h"])
        for spec in problem["boundary"].values()
        if spec["type"] == "robin"
    }
    if not values:
        return None
    if len(values) != 1:
        raise ValueError("Shared h inversion requires the same true h on every Robin boundary")
    return values.pop()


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
        str(config["sampling"].get("sensor_layout", "fixed_uniform")),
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
    inverse_config = config["inverse"]
    targets = list(inverse_config.get("targets", ["k"]))
    if not targets or len(targets) != len(set(targets)) or not set(targets).issubset({"k", "h"}):
        raise ValueError("inverse.targets must be a unique non-empty subset of ['k', 'h']")
    true_h = _shared_robin_h(config["problem"])
    if "h" in targets and true_h is None:
        raise ValueError("h inversion requires at least one Robin boundary")

    true_values = {"k": float(config["problem"]["k"])}
    if true_h is not None:
        true_values["h"] = true_h
    learned_values = {}
    if "k" in targets:
        learned_values["k"] = PositiveParameter.register(
            model,
            "k",
            float(inverse_config["initial_k"]),
            float(inverse_config.get("minimum_k", 1e-6)),
        )
    if "h" in targets:
        learned_values["h"] = PositiveParameter.register(
            model,
            "h",
            float(inverse_config["initial_h"]),
            float(inverse_config.get("minimum_h", 1e-6)),
        )
    model = model.to(device=device, dtype=dtype)

    def parameter_value(name: str):
        if name in learned_values:
            return learned_values[name]()
        return torch.as_tensor(true_values[name], device=device, dtype=dtype)

    network_lr = float(config["training"]["lr"])
    parameter_lr = float(config["training"].get("parameter_lr", network_lr))
    inverse_parameter_names = {f"raw_{name}" for name in targets}
    network_parameters = []
    inverse_parameters = []
    for name, parameter in model.named_parameters():
        if name in inverse_parameter_names:
            inverse_parameters.append(parameter)
        else:
            network_parameters.append(parameter)
    optimizer = torch.optim.Adam(
        [
            {"params": network_parameters, "lr": network_lr},
            {"params": inverse_parameters, "lr": parameter_lr},
        ]
    )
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
        conductivity = parameter_value("k")
        coefficient = parameter_value("h") if true_h is not None else None
        components = inverse_loss_components(
            model, conductivity, points, sensors, config["problem"], weights, h_value=coefficient
        )
        components["total"].backward()
        optimizer.step()
        row = {
            "epoch": epoch,
            **{name: float(value.detach().cpu()) for name, value in components.items()},
        }
        for name, true_value in true_values.items():
            estimate = float(parameter_value(name).detach().cpu())
            row[name] = estimate
            row[f"estimated_{name}"] = estimate
            row[f"true_{name}"] = true_value
            row[f"{name}_relative_error_percent"] = abs(estimate - true_value) / abs(true_value) * 100.0
        if epoch == 1 or epoch % eval_interval == 0 or epoch == epochs:
            with torch.no_grad():
                validation_data_loss = float(
                    torch.mean((model(validation_sensors[0]) - validation_sensors[1]) ** 2).detach().cpu()
                )
            row["validation_data_loss"] = validation_data_loss
            if scheduler is not None:
                scheduler.step(validation_data_loss)
            row["learning_rate"] = float(optimizer.param_groups[0]["lr"])
            row["parameter_learning_rate"] = float(optimizer.param_groups[1]["lr"])
            if validation_data_loss < best_validation:
                best_validation = validation_data_loss
                best_summary = dict(row)
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "metrics": best_summary}, run_dir / "checkpoint_best.pt")
        records.append(row)
        if epoch == 1 or epoch % log_interval == 0 or epoch == epochs:
            parameter_log = " ".join(
                f"{name}={row[name]:.8g} {name}_error={row[f'{name}_relative_error_percent']:.3f}%"
                for name in true_values
            )
            message = f"epoch={epoch} total={row['total']:.6e} data={row['data']:.6e} {parameter_log}"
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
    for name, true_value in true_values.items():
        estimate = float(parameter_value(name).detach().cpu())
        final_metrics[f"estimated_{name}"] = estimate
        final_metrics[f"true_{name}"] = true_value
        final_metrics[f"{name}_relative_error_percent"] = abs(estimate - true_value) / abs(true_value) * 100.0
    torch.save({"model_state": model.state_dict(), "epoch": epochs, "metrics": final_metrics}, run_dir / "checkpoint_last.pt")
    columns = sorted({key for row in records for key in row})
    with (run_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)
    plot_losses(records, run_dir / "figures" / "loss_components.png")
    plot_inverse_parameters(records, true_values, run_dir / "figures" / "inverse_parameters_curve.png")
    if list(true_values) == ["k"]:
        plot_inverse_k(records, true_values["k"], run_dir / "figures" / "inverse_k_curve.png")
    for index in sorted({0, len(fdm.t) // 2, len(fdm.t) - 1}):
        plot_field_triptych(
            fdm.temperature[index], prediction[index], fdm.x, fdm.y, float(fdm.t[index]),
            run_dir / "figures" / f"field_triptych_t{index:04d}.png",
        )
    best_checkpoint = torch.load(run_dir / "checkpoint_best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_checkpoint["model_state"])
    best_prediction = predict_on_fdm_grid(model, fdm, device, dtype)
    best_summary.update(regression_metrics(fdm.temperature, best_prediction, fdm.x, fdm.y))
    write_json({"final": final_metrics, "best": best_summary}, run_dir / "summary.json")
    plot_sensor_curves(sensor_np, temperature_np, model, device, dtype, run_dir / "figures" / "sensor_curves.png")
    for index in sorted({0, len(fdm.t) // 2, len(fdm.t) - 1}):
        plot_field_triptych(
            fdm.temperature[index], best_prediction[index], fdm.x, fdm.y, float(fdm.t[index]),
            run_dir / "figures" / f"field_triptych_best_t{index:04d}.png",
        )
    final_parameter_log = " ".join(
        f"estimated_{name}={final_metrics[f'estimated_{name}']:.8g}" for name in true_values
    )
    log_handle.write(f"completed training_seconds={elapsed:.3f} {final_parameter_log}\n")
    log_handle.close()
    return run_dir
