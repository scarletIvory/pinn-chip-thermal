import importlib.util
from pathlib import Path

import torch


def _load_module():
    script = Path(__file__).parents[1] / "scripts" / "analyze_loss_gradients.py"
    spec = importlib.util.spec_from_file_location("analyze_loss_gradients", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_gradient_l2_norm_matches_linear_derivative() -> None:
    module = _load_module()
    parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
    loss = torch.sum(parameter**2)

    norm = module.gradient_l2_norm(loss, [parameter])

    assert norm == 10.0


def test_gradient_l2_norm_handles_constant_component() -> None:
    module = _load_module()
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    assert module.gradient_l2_norm(torch.tensor(0.0), [parameter]) == 0.0
