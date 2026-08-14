import importlib.util
from pathlib import Path

import pandas as pd


def _load_module():
    script = Path(__file__).parents[1] / "scripts" / "plot_e6_convergence.py"
    spec = importlib.util.spec_from_file_location("plot_e6_convergence", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_aggregate_protocol_uses_sample_std(tmp_path: Path) -> None:
    module = _load_module()
    runs = []
    for index, values in enumerate(([1.0, 0.5], [3.0, 1.5])):
        run = tmp_path / f"run{index}"
        run.mkdir()
        pd.DataFrame(
            {
                "epoch": [1, 2],
                "total": values,
                "pde": values,
                "ic": values,
                "bc": values,
            }
        ).to_csv(run / "metrics.csv", index=False)
        runs.append(run)

    summary = module.aggregate_protocol(runs, "fixed")
    total_epoch1 = summary[(summary.component == "total") & (summary.epoch == 1)].iloc[0]

    assert total_epoch1["mean"] == 2.0
    assert total_epoch1["std"] == 2**0.5
    assert total_epoch1["run_count"] == 2
