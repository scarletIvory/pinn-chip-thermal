from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import regression_metrics


def test_zero_error_metrics():
    reference = np.array([1.0, 2.0, 3.0])
    metrics = regression_metrics(reference, reference.copy())
    assert metrics["relative_l2"] == pytest.approx(0.0)
    assert metrics["mae"] == pytest.approx(0.0)
    assert metrics["max_ae"] == pytest.approx(0.0)


def test_known_error_metrics():
    reference = np.array([1.0, 2.0])
    prediction = np.array([2.0, 2.0])
    metrics = regression_metrics(reference, prediction)
    assert metrics["mae"] == pytest.approx(0.5)
    assert metrics["max_ae"] == pytest.approx(1.0)
    assert metrics["relative_l2"] == pytest.approx(1.0 / np.sqrt(5.0))


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="Shape mismatch"):
        regression_metrics(np.zeros((2, 2)), np.zeros(4))

