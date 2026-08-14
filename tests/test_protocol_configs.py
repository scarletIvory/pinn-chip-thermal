from copy import deepcopy
from pathlib import Path

import yaml


ROOT = Path(__file__).parents[1]


def _load(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_e6_phased_config_only_changes_protocol_fields() -> None:
    baseline = _load("pinn_forward.yaml")
    phased = _load("pinn_forward_phased.yaml")
    schedule = phased["training"].pop("loss_weight_schedule")
    phased["run_id"] = baseline["run_id"]

    assert phased == baseline
    assert schedule[0]["start_epoch"] == 1
    assert schedule[0]["weights"]["pde"] == 0.1
    assert schedule[1]["start_epoch"] == 1001
    assert schedule[1]["weights"] == baseline["training"]["loss_weights"]


def test_initial_k_configs_only_change_initial_value_and_run_id() -> None:
    baseline = _load("pinn_inverse_k.yaml")
    baseline.pop("ablation")
    for filename, expected in (
        ("pinn_inverse_k_init002.yaml", 0.02),
        ("pinn_inverse_k_init015.yaml", 0.15),
    ):
        candidate = _load(filename)
        candidate_initial = candidate["inverse"]["initial_k"]
        candidate["inverse"]["initial_k"] = baseline["inverse"]["initial_k"]
        candidate["run_id"] = baseline["run_id"]

        assert candidate_initial == expected
        assert candidate == baseline


def test_all_protocol_configs_avoid_absolute_paths() -> None:
    for path in (ROOT / "configs").glob("*.yaml"):
        raw = path.read_text(encoding="utf-8")
        assert "C:\\" not in raw
        assert "/home/" not in raw
