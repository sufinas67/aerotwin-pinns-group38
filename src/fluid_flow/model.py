"""Physics-Informed Neural Network architecture for 2D incompressible fluid flow."""

import torch
import torch.nn as nn


_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
}


class SinActivation(nn.Module):
    """Sine activation for smooth higher-order derivatives."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)


def _make_activation(name: str) -> nn.Module:
    key = name.lower()
    if key == "sin":
        return SinActivation()
    if key in _ACTIVATIONS:
        return _ACTIVATIONS[key]()
    raise ValueError(
        f"Unsupported activation '{name}'. Choose from {sorted([*_ACTIVATIONS.keys(), 'sin'])}."
    )


class CylinderPINN(nn.Module):
    """MLP mapping physical coordinates (x, y, t) to (psi, p) or (u, v, p)."""

    def __init__(
        self,
        lb: tuple[float, float, float] | torch.Tensor,
        ub: tuple[float, float, float] | torch.Tensor,
        hidden_layers: int = 8,
        hidden_units: int = 32,
        activation: str = "tanh",
        formulation: str = "streamfunction",
        lambda1: float = 1.0,
        lambda2: float = 0.01,
        inverse_problem: bool = False,
    ) -> None:
        super().__init__()
        if formulation not in {"streamfunction", "primitive"}:
            raise ValueError(
                f"formulation must be 'streamfunction' or 'primitive', got '{formulation}'"
            )

        self.formulation = formulation
        self.inverse_problem = inverse_problem

        lb_tensor = torch.as_tensor(lb, dtype=torch.float32).view(1, 3)
        ub_tensor = torch.as_tensor(ub, dtype=torch.float32).view(1, 3)
        self.register_buffer("lb", lb_tensor)
        self.register_buffer("ub", ub_tensor)

        out_dim = 2 if formulation == "streamfunction" else 3
        layers: list[nn.Module] = []
        in_dim = 3
        for _ in range(hidden_layers):
            linear = nn.Linear(in_dim, hidden_units)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(_make_activation(activation))
            in_dim = hidden_units

        out_layer = nn.Linear(in_dim, out_dim)
        nn.init.xavier_normal_(out_layer.weight)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers)

        if inverse_problem:
            self.lambda1 = nn.Parameter(torch.tensor(float(lambda1), dtype=torch.float32))
            self.lambda2 = nn.Parameter(torch.tensor(float(lambda2), dtype=torch.float32))
        else:
            self.register_buffer(
                "lambda1", torch.tensor(float(lambda1), dtype=torch.float32)
            )
            self.register_buffer(
                "lambda2", torch.tensor(float(lambda2), dtype=torch.float32)
            )

    def forward(
        self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Normalize (x, y, t) to [-1, 1]^3 and return raw network outputs."""
        coords = torch.cat([x, y, t], dim=1)
        span = torch.clamp(self.ub - self.lb, min=1e-6)
        normalized = 2.0 * (coords - self.lb) / span - 1.0
        return self.net(normalized)
