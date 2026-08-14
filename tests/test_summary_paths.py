import importlib.util
from pathlib import Path


def _load_summary_module():
    script = Path(__file__).parents[1] / "scripts" / "summarize_selected_runs.py"
    spec = importlib.util.spec_from_file_location("summarize_selected_runs", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_artifact_path_preserves_decimal_noise_prefix() -> None:
    module = _load_summary_module()
    prefix = Path("results/metrics/ablation_sensor16_noise0.01")

    assert module.artifact_path(prefix, ".json") == Path(
        "results/metrics/ablation_sensor16_noise0.01.json"
    )
    assert module.artifact_path(prefix, ".csv") == Path(
        "results/metrics/ablation_sensor16_noise0.01.csv"
    )
