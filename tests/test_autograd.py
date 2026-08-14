from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.physics import temperature_derivatives


class AnalyticField(torch.nn.Module):
    def forward(self, points):
        x, y, t = points[:, 0:1], points[:, 1:2], points[:, 2:3]
        return x**3 + 2.0 * y**2 + 4.0 * t


def test_first_and_second_derivatives_match_analytic_function():
    points = torch.tensor([[0.2, 0.3, 0.4], [0.7, 0.1, 0.9]], requires_grad=True)
    _, tx, ty, tt, txx, tyy = temperature_derivatives(AnalyticField(), points)
    x, y = points[:, 0:1], points[:, 1:2]
    assert torch.allclose(tx, 3.0 * x**2)
    assert torch.allclose(ty, 4.0 * y)
    assert torch.allclose(tt, torch.full_like(tt, 4.0))
    assert torch.allclose(txx, 6.0 * x)
    assert torch.allclose(tyy, torch.full_like(tyy, 4.0))

