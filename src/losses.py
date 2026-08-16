from __future__ import annotations

from .physics import heat_residual, temperature_derivatives


def mse(value, target=None):
    import torch

    if target is None:
        target = torch.zeros_like(value)
    return torch.mean((value - target) ** 2)


def _normal_gradient(side: str, tx, ty):
    if side == "left":
        return -tx
    if side == "right":
        return tx
    if side == "bottom":
        return -ty
    if side == "top":
        return ty
    raise ValueError(f"Unsupported boundary side: {side}")


def boundary_loss(model, boundary_points: dict, problem: dict, k_value=None, h_value=None):
    import torch

    conductivity = k_value
    if conductivity is None:
        conductivity = torch.as_tensor(
            float(problem["k"]), device=next(model.parameters()).device, dtype=next(model.parameters()).dtype
        )
    losses = []
    for side, points in boundary_points.items():
        spec = problem["boundary"][side]
        kind = spec["type"]
        if kind == "dirichlet":
            prediction = model(points)
            target = torch.full_like(prediction, float(spec.get("value", 0.0)))
            losses.append(mse(prediction, target))
        elif kind in {"neumann", "adiabatic"}:
            local = points.clone().detach().requires_grad_(True)
            _, tx, ty, _, _, _ = temperature_derivatives(model, local)
            normal_gradient = _normal_gradient(side, tx, ty)
            flux = torch.full_like(normal_gradient, float(spec.get("flux", 0.0)))
            losses.append(mse(-conductivity * normal_gradient, flux))
        elif kind == "robin":
            local = points.clone().detach().requires_grad_(True)
            temperature, tx, ty, _, _, _ = temperature_derivatives(model, local)
            normal_gradient = _normal_gradient(side, tx, ty)
            coefficient = h_value
            if coefficient is None:
                coefficient = torch.as_tensor(float(spec["h"]), device=local.device, dtype=local.dtype)
            ambient = torch.full_like(temperature, float(spec.get("ambient", 0.0)))
            residual = -conductivity * normal_gradient - coefficient * (temperature - ambient)
            losses.append(mse(residual))
        else:
            raise ValueError(f"Unsupported PINN boundary type: {kind}")
    return torch.stack(losses).mean()


def forward_loss_components(model, points, problem: dict, weights: dict, sensors=None):
    import torch

    interior = points.interior.clone().detach().requires_grad_(True)
    residual, _ = heat_residual(model, interior, problem)
    pde = mse(residual)
    initial = mse(model(points.initial), torch.full((len(points.initial), 1), float(problem["T0"]), device=points.initial.device, dtype=points.initial.dtype))
    boundary = boundary_loss(model, points.boundaries, problem)
    data = (
        mse(model(sensors[0]), sensors[1])
        if sensors is not None
        else torch.zeros((), device=interior.device, dtype=interior.dtype)
    )
    total = (
        weights["pde"] * pde
        + weights["ic"] * initial
        + weights["bc"] * boundary
        + weights.get("data", 0.0) * data
    )
    return {"total": total, "pde": pde, "ic": initial, "bc": boundary, "data": data}


def inverse_loss_components(model, k_value, points, sensors, problem: dict, weights: dict, h_value=None):
    import torch

    interior = points.interior.clone().detach().requires_grad_(True)
    residual, _ = heat_residual(model, interior, problem, k=k_value)
    pde = mse(residual)
    initial = mse(model(points.initial), torch.full((len(points.initial), 1), float(problem["T0"]), device=points.initial.device, dtype=points.initial.dtype))
    boundary = boundary_loss(model, points.boundaries, problem, k_value=k_value, h_value=h_value)
    sensor_points, sensor_temperature = sensors
    data = mse(model(sensor_points), sensor_temperature)
    total = (
        weights["pde"] * pde
        + weights["ic"] * initial
        + weights["bc"] * boundary
        + weights["data"] * data
    )
    return {"total": total, "pde": pde, "ic": initial, "bc": boundary, "data": data}
