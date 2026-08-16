from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_field_triptych(reference, prediction, x, y, time_value: float, path) -> None:
    error = np.abs(prediction - reference)
    vmin = min(float(reference.min()), float(prediction.min()))
    vmax = max(float(reference.max()), float(prediction.max()))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for axis, field, title in zip(
        axes, (reference, prediction, error), ("FDM", "PINN", "Absolute error")
    ):
        image = axis.imshow(
            field,
            origin="lower",
            extent=(x[0], x[-1], y[0], y[-1]),
            aspect="equal",
            cmap="inferno" if title != "Absolute error" else "viridis",
            vmin=vmin if title != "Absolute error" else None,
            vmax=vmax if title != "Absolute error" else None,
        )
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.suptitle(f"Temperature field at t={time_value:.4g}")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_losses(records: list[dict], path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    epochs = [row["epoch"] for row in records]
    for key in ("total", "pde", "ic", "bc", "data"):
        if key in records[0]:
            values = np.maximum([row[key] for row in records], np.finfo(float).tiny)
            axis.semilogy(epochs, values, label=key)
    axis.set_xlabel("epoch")
    axis.set_ylabel("loss")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_inverse_k(records: list[dict], true_k: float, path) -> None:
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    axis.plot([row["epoch"] for row in records], [row["k"] for row in records], label="estimated k")
    axis.axhline(true_k, color="black", linestyle="--", label="true k")
    axis.set_xlabel("epoch")
    axis.set_ylabel("thermal conductivity k")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_inverse_parameters(records: list[dict], true_values: dict[str, float], path) -> None:
    fig, axes = plt.subplots(len(true_values), 1, figsize=(7, 3.5 * len(true_values)), constrained_layout=True)
    if len(true_values) == 1:
        axes = [axes]
    epochs = [row["epoch"] for row in records]
    for axis, (name, true_value) in zip(axes, true_values.items()):
        axis.plot(epochs, [row[name] for row in records], label=f"estimated {name}")
        axis.axhline(true_value, color="black", linestyle="--", label=f"true {name}")
        axis.set_xlabel("epoch")
        axis.set_ylabel(name)
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_fdm_slices(result, path) -> None:
    indices = [0, len(result.t) // 2, len(result.t) - 1]
    vmin = float(result.temperature.min())
    vmax = float(result.temperature.max())
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
    for axis, index in zip(axes, indices):
        image = axis.imshow(
            result.temperature[index], origin="lower",
            extent=(result.x[0], result.x[-1], result.y[0], result.y[-1]),
            cmap="inferno", vmin=vmin, vmax=vmax, aspect="equal",
        )
        axis.set_title(f"t={result.t[index]:.4g}")
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_sensor_curves(sensor_points, sensor_temperature, model, device, dtype, path, max_sensors: int = 4) -> None:
    import torch

    points = np.asarray(sensor_points)
    temperatures = np.asarray(sensor_temperature).reshape(-1)
    with torch.no_grad():
        prediction = model(torch.as_tensor(points, device=device, dtype=dtype)).cpu().numpy().reshape(-1)
    coordinates = []
    for x_value, y_value in points[:, :2]:
        coordinate = (float(x_value), float(y_value))
        if coordinate not in coordinates:
            coordinates.append(coordinate)
    fig, axis = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    for index, coordinate in enumerate(coordinates[:max_sensors]):
        mask = np.isclose(points[:, 0], coordinate[0]) & np.isclose(points[:, 1], coordinate[1])
        order = np.argsort(points[mask, 2])
        times = points[mask, 2][order]
        axis.plot(times, temperatures[mask][order], marker="o", markersize=3, label=f"obs {index + 1}")
        axis.plot(times, prediction[mask][order], linestyle="--", label=f"PINN {index + 1}")
    axis.set_xlabel("time")
    axis.set_ylabel("temperature")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def ensure_parent(path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target
