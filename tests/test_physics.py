from __future__ import annotations

import numpy as np
import pytest

from src.physics import source_numpy
from src.sampling import fixed_sensor_data, split_sensor_data
from src.fdm_solver import FDMResult


def test_constant_source_broadcasts():
    x, y = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 3), indexing="xy")
    result = source_numpy(x, y, {"type": "constant", "amplitude": 3.0})
    assert result.shape == (3, 4)
    assert np.allclose(result, 3.0)


def test_gaussian_source_peaks_at_center():
    values = source_numpy(
        np.array([0.5, 0.0]), np.array([0.5, 0.0]),
        {"type": "gaussian", "amplitude": 2.0, "center": [0.5, 0.5], "sigma": 0.1},
    )
    assert values[0] == pytest.approx(2.0)
    assert values[1] < values[0]


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError, match="Unsupported"):
        source_numpy(np.array([0.0]), np.array([0.0]), {"type": "mystery"})


def test_sensor_split_holds_out_complete_time_slices():
    points = np.array([[0.2, 0.2, time] for time in (0.1, 0.2, 0.3, 0.4)] * 2)
    temperatures = np.arange(len(points), dtype=float)[:, None]
    (train_points, _), (validation_points, _) = split_sensor_data(points, temperatures, 0.25, 42)
    assert len(np.intersect1d(np.unique(train_points[:, 2]), np.unique(validation_points[:, 2]))) == 0
    assert len(train_points) + len(validation_points) == len(points)


def test_fixed_sensors_cover_interior_instead_of_hugging_boundaries():
    coordinates = np.linspace(0.0, 1.0, 41)
    result = FDMResult(
        np.zeros((3, 41, 41)), coordinates, coordinates, np.linspace(0.0, 0.1, 3), 0.1
    )
    points, _ = fixed_sensor_data(result, 16, 0.0, 42)
    assert points[:, 0].min() >= 0.15
    assert points[:, 0].max() <= 0.85 + 1e-12
    assert np.any(np.abs(points[:, 0] - 0.5) <= 0.15)


def test_boundary_aware_sensors_include_near_boundary_locations():
    coordinates = np.linspace(0.0, 1.0, 41)
    result = FDMResult(
        np.zeros((3, 41, 41)), coordinates, coordinates, np.linspace(0.0, 0.1, 3), 0.1
    )
    points, _ = fixed_sensor_data(result, 16, 0.0, 42, layout="boundary_aware")
    assert points[:, 0].min() == pytest.approx(0.05)
    assert points[:, 0].max() == pytest.approx(0.95)
    assert points[:, 1].min() == pytest.approx(0.05)
    assert points[:, 1].max() == pytest.approx(0.95)


def test_boundary_inclusive_sensors_include_robin_boundary_locations():
    coordinates = np.linspace(0.0, 1.0, 41)
    result = FDMResult(
        np.zeros((3, 41, 41)), coordinates, coordinates, np.linspace(0.0, 0.1, 3), 0.1
    )
    points, _ = fixed_sensor_data(result, 16, 0.0, 42, layout="boundary_inclusive")
    spatial = np.unique(points[:, :2], axis=0)
    on_boundary = (
        np.isclose(spatial[:, 0], 0.0)
        | np.isclose(spatial[:, 0], 1.0)
        | np.isclose(spatial[:, 1], 0.0)
        | np.isclose(spatial[:, 1], 1.0)
    )
    assert len(spatial) == 16
    assert on_boundary.sum() == 12
    assert (~on_boundary).sum() == 4


def test_unknown_sensor_layout_is_rejected():
    coordinates = np.linspace(0.0, 1.0, 5)
    result = FDMResult(
        np.zeros((3, 5, 5)), coordinates, coordinates, np.linspace(0.0, 0.1, 3), 0.1
    )
    with pytest.raises(ValueError, match="Unsupported sensor layout"):
        fixed_sensor_data(result, 4, 0.0, 42, layout="unknown")
