from __future__ import annotations

import numpy as np


def regression_metrics(reference, prediction, x=None, y=None) -> dict[str, float]:
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if reference.shape != prediction.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} != {prediction.shape}")
    error = prediction - reference
    denominator = np.linalg.norm(reference.ravel())
    relative_l2 = np.linalg.norm(error.ravel()) / max(denominator, np.finfo(float).eps)
    metrics = {
        "relative_l2": float(relative_l2),
        "mae": float(np.mean(np.abs(error))),
        "max_ae": float(np.max(np.abs(error))),
        "reference_max": float(np.max(reference)),
        "prediction_max": float(np.max(prediction)),
        "max_temperature_error": float(abs(np.max(prediction) - np.max(reference))),
    }
    if reference.ndim >= 2:
        reference_field = reference[-1] if reference.ndim == 3 else reference
        prediction_field = prediction[-1] if prediction.ndim == 3 else prediction
        reference_hotspot = np.unravel_index(np.argmax(reference_field), reference_field.shape)
        prediction_hotspot = np.unravel_index(np.argmax(prediction_field), prediction_field.shape)
        if x is not None and y is not None:
            dx = float(x[prediction_hotspot[-1]] - x[reference_hotspot[-1]])
            dy = float(y[prediction_hotspot[-2]] - y[reference_hotspot[-2]])
            metrics["hotspot_position_error"] = float(np.hypot(dx, dy))
        else:
            metrics["hotspot_index_error"] = float(
                np.linalg.norm(np.asarray(prediction_hotspot) - np.asarray(reference_hotspot))
            )
    return metrics


def predict_on_fdm_grid(model, fdm_result, device, dtype, batch_size: int = 65536):
    import torch

    tt, yy, xx = np.meshgrid(fdm_result.t, fdm_result.y, fdm_result.x, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel(), tt.ravel()))
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(points), batch_size):
            batch = torch.as_tensor(points[start : start + batch_size], device=device, dtype=dtype)
            outputs.append(model(batch).cpu().numpy())
    return np.concatenate(outputs).reshape(fdm_result.temperature.shape)
