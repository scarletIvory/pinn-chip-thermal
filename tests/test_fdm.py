from __future__ import annotations

import copy

import numpy as np
import pytest

from src.fdm_solver import solve_fdm, stability_number


def base_config():
    return {
        "problem": {
            "Lx": 1.0,
            "Ly": 1.0,
            "tf": 0.05,
            "rho": 1.0,
            "c": 1.0,
            "k": 0.1,
            "T0": 2.0,
            "source": {"type": "constant", "amplitude": 0.0},
            "boundary": {
                side: {"type": "dirichlet", "value": 2.0}
                for side in ("left", "right", "bottom", "top")
            },
        },
        "fdm": {"nx": 11, "ny": 13, "nt": 21, "scheme": "explicit_euler"},
    }


def test_shape_and_constant_solution():
    result = solve_fdm(base_config())
    assert result.temperature.shape == (21, 13, 11)
    assert np.allclose(result.temperature, 2.0)


def test_unstable_grid_is_rejected():
    config = base_config()
    config["fdm"]["nt"] = 2
    assert stability_number(config["problem"], config["fdm"]) > 0.5
    with pytest.raises(ValueError, match="unstable"):
        solve_fdm(config)


def test_symmetric_source_produces_symmetric_field():
    config = base_config()
    config["problem"]["T0"] = 0.0
    config["problem"]["source"] = {
        "type": "gaussian", "amplitude": 1.0, "center": [0.5, 0.5], "sigma": 0.1
    }
    for side in config["problem"]["boundary"].values():
        side["value"] = 0.0
    config["fdm"].update({"nx": 11, "ny": 11, "nt": 21})
    field = solve_fdm(config).temperature[-1]
    assert np.allclose(field, np.flip(field, axis=0), atol=1e-12)
    assert np.allclose(field, np.flip(field, axis=1), atol=1e-12)


def test_boundary_and_initial_values_are_enforced():
    result = solve_fdm(base_config())
    assert np.allclose(result.temperature[0], 2.0)
    assert np.allclose(result.temperature[:, :, 0], 2.0)
    assert np.allclose(result.temperature[:, :, -1], 2.0)

