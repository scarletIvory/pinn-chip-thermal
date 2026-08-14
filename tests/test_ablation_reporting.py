import importlib.util
from pathlib import Path

import pandas as pd


def _load_report_module():
    script = Path(__file__).parents[1] / "scripts" / "make_report_figures.py"
    spec = importlib.util.spec_from_file_location("make_report_figures", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_summarize_axis_keeps_recovery_failures_separate() -> None:
    module = _load_report_module()
    frame = pd.DataFrame(
        {
            "noise_level": [0.01, 0.01, 0.01],
            "k_relative_error_percent": [1.0, 6.0, 8.0],
            "relative_l2": [0.01, 0.02, 0.03],
            "recovery_success": [True, False, False],
        }
    )

    summary = module.summarize_axis(frame, "noise_level").iloc[0]

    assert summary["run_count"] == 3
    assert summary["recovery_success_count"] == 1
    assert summary["recovery_failure_count"] == 2
    assert summary["recovery_success_rate"] == 1 / 3
