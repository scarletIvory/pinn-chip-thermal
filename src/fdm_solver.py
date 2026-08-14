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


def _apply_boundary(field: np.ndarray, problem: dict[str, Any], dx: float, dy: float) -> None:
    boundary = problem["boundary"]

    def side(name: str, adjacent, spacing: float) -> np.ndarray | float:
        spec = boundary[name]
        kind = spec["type"]
        if kind == "dirichlet":
            return float(spec.get("value", 0.0))
        if kind in {"neumann", "adiabatic"}:
            flux = float(spec.get("flux", 0.0))
            return adjacent + flux * spacing / float(problem["k"])
        raise ValueError(f"Unsupported boundary type for {name}: {kind}")

    field[:, 0] = side("left", field[:, 1], dx)
    field[:, -1] = side("right", field[:, -2], dx)
    field[0, :] = side("bottom", field[1, :], dy)
    field[-1, :] = side("top", field[-2, :], dy)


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

