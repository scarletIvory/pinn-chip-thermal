from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrainingPoints:
    interior: object
    initial: object
    boundaries: dict[str, object]


def sample_training_points(problem: dict, sampling: dict, device, dtype, seed: int) -> TrainingPoints:
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    lx, ly, tf = float(problem["Lx"]), float(problem["Ly"]), float(problem["tf"])

    def rand(rows: int):
        return torch.rand((rows, 3), generator=generator, dtype=dtype).to(device)

    interior = rand(int(sampling["Nf"]))
    interior[:, 0] *= lx
    interior[:, 1] *= ly
    interior[:, 2] *= tf

    initial = rand(int(sampling["Nic"]))
    initial[:, 0] *= lx
    initial[:, 1] *= ly
    initial[:, 2] = 0.0

    count = int(sampling["Nbc"])
    boundaries = {}
    for index, side in enumerate(("left", "right", "bottom", "top")):
        points = rand(count)
        points[:, 0] *= lx
        points[:, 1] *= ly
        points[:, 2] *= tf
        if side == "left":
            points[:, 0] = 0.0
        elif side == "right":
            points[:, 0] = lx
        elif side == "bottom":
            points[:, 1] = 0.0
        else:
            points[:, 1] = ly
        boundaries[side] = points
    return TrainingPoints(interior, initial, boundaries)


def fixed_sensor_data(fdm_result, count: int, noise_level: float, seed: int, layout: str = "fixed_uniform"):
    """Select deterministic spatial sensors and use all nonzero FDM times."""
    if count < 1:
        raise ValueError("Sensor count must be positive")
    side = int(np.ceil(np.sqrt(count)))
    if layout == "fixed_uniform":
        lower, upper = 0.15, 0.85
    elif layout == "boundary_aware":
        lower, upper = 0.05, 0.95
    elif layout == "boundary_inclusive":
        lower, upper = 0.0, 1.0
    else:
        raise ValueError(f"Unsupported sensor layout: {layout}")
    x_targets = np.linspace(lower * fdm_result.x[-1], upper * fdm_result.x[-1], side)
    y_targets = np.linspace(lower * fdm_result.y[-1], upper * fdm_result.y[-1], side)
    x_indices = np.asarray([np.argmin(np.abs(fdm_result.x - value)) for value in x_targets])
    y_indices = np.asarray([np.argmin(np.abs(fdm_result.y - value)) for value in y_targets])
    spatial = [(iy, ix) for iy in y_indices for ix in x_indices][:count]
    time_indices = np.linspace(1, len(fdm_result.t) - 1, min(20, len(fdm_result.t) - 1), dtype=int)
    rows = []
    values = []
    for it in time_indices:
        for iy, ix in spatial:
            rows.append((fdm_result.x[ix], fdm_result.y[iy], fdm_result.t[it]))
            values.append(fdm_result.temperature[it, iy, ix])
    points = np.asarray(rows, dtype=np.float64)
    temperatures = np.asarray(values, dtype=np.float64)[:, None]
    if noise_level > 0:
        rng = np.random.default_rng(seed)
        scale = noise_level * (fdm_result.temperature.max() - fdm_result.temperature.min())
        temperatures = temperatures + rng.normal(0.0, scale, size=temperatures.shape)
    return points, temperatures


def split_sensor_data(points, temperatures, validation_fraction: float, seed: int):
    """Hold out complete time slices so checkpoint selection cannot use true k."""
    points = np.asarray(points)
    temperatures = np.asarray(temperatures)
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    unique_times = np.unique(points[:, 2])
    if len(unique_times) < 2:
        raise ValueError("At least two sensor time slices are required")
    rng = np.random.default_rng(seed)
    shuffled = unique_times.copy()
    rng.shuffle(shuffled)
    validation_count = max(1, int(round(len(unique_times) * validation_fraction)))
    validation_times = shuffled[:validation_count]
    validation_mask = np.isin(points[:, 2], validation_times)
    return (
        (points[~validation_mask], temperatures[~validation_mask]),
        (points[validation_mask], temperatures[validation_mask]),
    )
