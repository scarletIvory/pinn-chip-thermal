import numpy as np
import pytest
import torch

from src.fdm_solver import robin_boundary_value, solve_fdm
from src.losses import _normal_gradient, boundary_loss


def robin_problem():
    return {
        "Lx": 1.0,
        "Ly": 1.0,
        "tf": 0.1,
        "rho": 1.0,
        "c": 1.0,
        "k": 0.1,
        "T0": 0.0,
        "source": {"type": "constant", "value": 0.0},
        "boundary": {
            side: {"type": "robin", "h": 0.2, "ambient": 0.0}
            for side in ("left", "right", "bottom", "top")
        },
    }


def test_robin_fdm_value_satisfies_discrete_flux_balance():
    adjacent, k, h, ambient, spacing = 3.0, 0.4, 0.7, 1.5, 0.1
    boundary = robin_boundary_value(adjacent, k, h, ambient, spacing)
    conductive_flux = -k * (boundary - adjacent) / spacing
    convective_flux = h * (boundary - ambient)
    assert conductive_flux == pytest.approx(convective_flux)


def test_robin_limits_match_adiabatic_and_ambient_temperature():
    adjacent = np.array([1.0, 2.0, 3.0])
    assert np.allclose(robin_boundary_value(adjacent, 0.1, 0.0, 0.0, 0.05), adjacent)
    strong = robin_boundary_value(adjacent, 0.1, 1.0e12, 0.25, 0.05)
    assert np.allclose(strong, 0.25, atol=1e-9)


def test_zero_source_at_ambient_is_steady_under_robin_boundary():
    problem = robin_problem()
    problem["T0"] = 0.25
    for spec in problem["boundary"].values():
        spec["ambient"] = 0.25
    result = solve_fdm({"problem": problem, "fdm": {"nx": 11, "ny": 11, "nt": 21}})
    assert np.allclose(result.temperature, 0.25)


def test_outward_normal_signs_are_explicit():
    tx = torch.tensor([[2.0]])
    ty = torch.tensor([[3.0]])
    assert _normal_gradient("left", tx, ty).item() == -2.0
    assert _normal_gradient("right", tx, ty).item() == 2.0
    assert _normal_gradient("bottom", tx, ty).item() == -3.0
    assert _normal_gradient("top", tx, ty).item() == 3.0


def test_pinn_robin_residual_uses_outward_normals():
    class QuadraticX(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.slope = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, points):
            return self.slope * points[:, :1] ** 2

    model = QuadraticX()
    points = {
        "left": torch.tensor([[0.0, 0.5, 0.2]]),
        "right": torch.tensor([[1.0, 0.5, 0.2]]),
    }
    problem = {
        "k": 1.0,
        "boundary": {
            "left": {"type": "robin", "h": 1.0, "ambient": 0.0},
            "right": {"type": "robin", "h": 1.0, "ambient": 3.0},
        },
    }
    assert boundary_loss(model, points, problem).item() == pytest.approx(0.0, abs=1e-12)


def test_robin_rejects_nonphysical_coefficients():
    with pytest.raises(ValueError):
        robin_boundary_value(1.0, 0.0, 0.2, 0.0, 0.1)
    with pytest.raises(ValueError):
        robin_boundary_value(1.0, 0.1, -0.2, 0.0, 0.1)
