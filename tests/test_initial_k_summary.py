import importlib.util
from pathlib import Path

import numpy as np


def _load_module():
    script = Path(__file__).parents[1] / "scripts" / "summarize_initial_k_sensitivity.py"
    spec = importlib.util.spec_from_file_location("summarize_initial_k_sensitivity", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_sensor_max_difference_reports_each_field(tmp_path: Path) -> None:
    module = _load_module()
    left = tmp_path / "left.npz"
    right = tmp_path / "right.npz"
    np.savez(left, points=np.array([[0.0, 1.0]]), temperature=np.array([[2.0]]))
    np.savez(right, points=np.array([[0.0, 1.5]]), temperature=np.array([[2.25]]))

    differences = module.sensor_max_difference(left, right)

    assert differences == {"points": 0.5, "temperature": 0.25}
