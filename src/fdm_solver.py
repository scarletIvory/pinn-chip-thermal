from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .physics import source_numpy


@dataclass(frozen=True)
class FDMResult:
    temperature: np.ndarray
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    stability_number: float


def stability_number(problem: dict[str, Any], fdm: dict[str, Any]) -> float:
    nx, ny, nt = int(fdm["nx"]), int(fdm["ny"]), int(fdm["nt"])
    if min(nx, ny, nt) < 2:
        raise ValueError("nx, ny and nt must be at least 2")
    dx = float(problem["Lx"]) / (nx - 1)
    dy = float(problem["Ly"]) / (ny - 1)
    dt = float(problem["tf"]) / (nt - 1)
    alpha = float(problem["k"]) / (float(problem["rho"]) * float(problem["c"]))
    return alpha * dt * (1.0 / dx**2 + 1.0 / dy**2)


def robin_boundary_value(adjacent, conductivity: float, h: float, ambient: float, spacing: float):
    """First-order Robin boundary value for -k*dT/dn = h*(T-T_inf)."""
    if conductivity <= 0:
        raise ValueError("Robin boundary requires positive conductivity")
    if h < 0:
        raise ValueError("Robin boundary requires non-negative h")
    denominator = conductivity + h * spacing
    return (conductivity * adjacent + h * spacing * ambient) / denominator


def _apply_boundary(field: np.ndarray, problem: dict[str, Any], dx: float, dy: float) -> None:
    boundary = problem["boundary"]
    original = field.copy()

    def side(name: str, adjacent, spacing: float) -> np.ndarray | float:
        spec = boundary[name]
        kind = spec["type"]
        if kind == "dirichlet":
            return float(spec.get("value", 0.0))
        if kind in {"neumann", "adiabatic"}:
            flux = float(spec.get("flux", 0.0))
            return adjacent - flux * spacing / float(problem["k"])
        if kind == "robin":
            return robin_boundary_value(
                adjacent,
                float(problem["k"]),
                float(spec["h"]),
                float(spec.get("ambient", 0.0)),
                spacing,
            )
        raise ValueError(f"Unsupported boundary type for {name}: {kind}")

    left = np.broadcast_to(side("left", original[:, 1], dx), (field.shape[0],)).copy()
    right = np.broadcast_to(side("right", original[:, -2], dx), (field.shape[0],)).copy()
    bottom = np.broadcast_to(side("bottom", original[1, :], dy), (field.shape[1],)).copy()
    top = np.broadcast_to(side("top", original[-2, :], dy), (field.shape[1],)).copy()

    field[1:-1, 0] = left[1:-1]
    field[1:-1, -1] = right[1:-1]
    field[0, 1:-1] = bottom[1:-1]
    field[-1, 1:-1] = top[1:-1]
    field[0, 0] = 0.5 * (left[0] + bottom[0])
    field[0, -1] = 0.5 * (right[0] + bottom[-1])
    field[-1, 0] = 0.5 * (left[-1] + top[0])
    field[-1, -1] = 0.5 * (right[-1] + top[-1])


def solve_fdm(config: dict[str, Any]) -> FDMResult:
    problem, fdm = config["problem"], config["fdm"]
    if fdm.get("scheme", "explicit_euler") != "explicit_euler":
        raise ValueError("Only explicit_euler is implemented")
    nx, ny, nt = int(fdm["nx"]), int(fdm["ny"]), int(fdm["nt"])
    x = np.linspace(0.0, float(problem["Lx"]), nx)
    y = np.linspace(0.0, float(problem["Ly"]), ny)
    t = np.linspace(0.0, float(problem["tf"]), nt)
    dx, dy, dt = x[1] - x[0], y[1] - y[0], t[1] - t[0]
    stability = stability_number(problem, fdm)
    if stability > 0.5 + 1e-12:
        raise ValueError(f"Explicit FDM unstable: stability number {stability:.6g} > 0.5")

    temperature = np.empty((nt, ny, nx), dtype=np.float64)
    temperature[0] = float(problem["T0"])
    _apply_boundary(temperature[0], problem, dx, dy)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    source = source_numpy(xx, yy, problem["source"])
    alpha = float(problem["k"]) / (float(problem["rho"]) * float(problem["c"]))
    source_factor = dt / (float(problem["rho"]) * float(problem["c"]))

    for n in range(nt - 1):
        current = temperature[n]
        next_field = current.copy()
        lap_x = (current[1:-1, 2:] - 2.0 * current[1:-1, 1:-1] + current[1:-1, :-2]) / dx**2
        lap_y = (current[2:, 1:-1] - 2.0 * current[1:-1, 1:-1] + current[:-2, 1:-1]) / dy**2
        next_field[1:-1, 1:-1] = (
            current[1:-1, 1:-1]
            + alpha * dt * (lap_x + lap_y)
            + source_factor * source[1:-1, 1:-1]
        )
        _apply_boundary(next_field, problem, dx, dy)
        temperature[n + 1] = next_field
    return FDMResult(temperature, x, y, t, stability)


def save_fdm(result: FDMResult, path) -> None:
    np.savez_compressed(
        path,
        temperature=result.temperature,
        x=result.x,
        y=result.y,
        t=result.t,
        stability_number=result.stability_number,
    )
