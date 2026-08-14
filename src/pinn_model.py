from __future__ import annotations


def _activation(name: str):
    import torch.nn as nn

    activations = {"tanh": nn.Tanh, "silu": nn.SiLU}
    try:
        return activations[name.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported activation: {name}") from error


def build_mlp(network: dict, problem: dict):
    import torch
    import torch.nn as nn

    layers = int(network["layers"])
    width = int(network["width"])
    if layers < 1 or width < 1:
        raise ValueError("layers and width must be positive")
    activation = _activation(str(network.get("activation", "tanh")))

    class HeatMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(
                "lower", torch.tensor([0.0, 0.0, 0.0], dtype=torch.get_default_dtype())
            )
            self.register_buffer(
                "upper",
                torch.tensor(
                    [float(problem["Lx"]), float(problem["Ly"]), float(problem["tf"])],
                    dtype=torch.get_default_dtype(),
                ),
            )
            modules = [nn.Linear(3, width), activation()]
            for _ in range(layers - 1):
                modules.extend([nn.Linear(width, width), activation()])
            modules.append(nn.Linear(width, 1))
            self.net = nn.Sequential(*modules)
            self.reset_parameters()

        def reset_parameters(self):
            for module in self.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_normal_(module.weight)
                    nn.init.zeros_(module.bias)

        def forward(self, points):
            if network.get("input_scaling", "minus_one_to_one") == "minus_one_to_one":
                points = 2.0 * (points - self.lower) / (self.upper - self.lower) - 1.0
            return self.net(points)

    return HeatMLP()


def inverse_softplus(value: float) -> float:
    import math

    if value <= 0:
        raise ValueError("Softplus target must be positive")
    return math.log(math.expm1(value))


class PositiveParameter:
    """Small holder that registers an unconstrained scalar on a model."""

    @staticmethod
    def register(model, name: str, initial: float, minimum: float = 1e-6):
        import torch
        import torch.nn.functional as functional

        raw = torch.nn.Parameter(
            torch.tensor(inverse_softplus(initial - minimum), dtype=torch.get_default_dtype())
        )
        model.register_parameter(f"raw_{name}", raw)

        def value():
            return functional.softplus(getattr(model, f"raw_{name}")) + minimum

        return value

