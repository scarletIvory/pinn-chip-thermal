from __future__ import annotations

from typing import Any

import numpy as np


def source_numpy(x: np.ndarray, y: np.ndarray, source: dict[str, Any]) -> np.ndarray:
    kind = source.get("type", "constant")
    amplitude = float(source.get("amplitude", 0.0))
    if kind == "constant":
        return np.full(np.broadcast(x, y).shape, amplitude, dtype=float)
    if kind == "gaussian":
        cx, cy = source.get("center", [0.5, 0.5])
        sigma = float(source.get("sigma", 0.1))
        if sigma <= 0:
            raise ValueError("Gaussian source sigma must be positive")
        return amplitude * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma**2))
    raise ValueError(f"Unsupported source type: {kind}")


def source_torch(x, y, source: dict[str, Any]):
    import torch

    kind = source.get("type", "constant")
    amplitude = float(source.get("amplitude", 0.0))
    if kind == "constant":
        return torch.ones_like(x) * amplitude
    if kind == "gaussian":
        cx, cy = source.get("center", [0.5, 0.5])
        sigma = float(source.get("sigma", 0.1))
        if sigma <= 0:
            raise ValueError("Gaussian source sigma must be positive")
        return amplitude * torch.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma**2))
    raise ValueError(f"Unsupported source type: {kind}")


def temperature_derivatives(model, points):
    import torch

    if not points.requires_grad:
        points = points.clone().detach().requires_grad_(True)
    temperature = model(points)
    first = torch.autograd.grad(
        temperature,
        points,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
        retain_graph=True,
    )[0]
    tx, ty, tt = first[:, 0:1], first[:, 1:2], first[:, 2:3]
    second_x = torch.autograd.grad(
        tx,
        points,
        grad_outputs=torch.ones_like(tx),
        create_graph=True,
        retain_graph=True,
    )[0]
    second_y = torch.autograd.grad(
        ty,
        points,
        grad_outputs=torch.ones_like(ty),
        create_graph=True,
        retain_graph=True,
    )[0]
    return temperature, tx, ty, tt, second_x[:, 0:1], second_y[:, 1:2]


def heat_residual(model, points, problem: dict[str, Any], k=None):
    temperature, _, _, tt, txx, tyy = temperature_derivatives(model, points)
    rho = float(problem["rho"])
    c = float(problem["c"])
    conductivity = float(problem["k"]) if k is None else k
    q = source_torch(points[:, 0:1], points[:, 1:2], problem["source"])
    return rho * c * tt - conductivity * (txx + tyy) - q, temperature

