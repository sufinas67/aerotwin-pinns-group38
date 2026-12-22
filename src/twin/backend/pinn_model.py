"""Bounded-output PyTorch PINN for the simplified AeroTwin heat demo.

All predictions are constrained to [AMBIENT_C, ROOT_C] by construction.
This is a numerical safeguard for the demo assumptions, not proof of physical accuracy.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALPHA = 0.01                 # Assumed demo value; replace with validated material data.
AMBIENT_C = 300.0            # Synthetic demo boundary/initial condition.
ROOT_C = 800.0               # Synthetic demo blade-root condition.
TIME_MAX = 10.0
COORD_SCALE = (0.5, 0.3, 3.0, TIME_MAX)


class HeatPINN(nn.Module):
    def __init__(self, width: int = 64, depth: int = 4):
        super().__init__()
        layers = [nn.Linear(4, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward_theta(self, coordinates: torch.Tensor) -> torch.Tensor:
        scale = coordinates.new_tensor(COORD_SCALE)
        normalized = coordinates / scale
        # Strictly bounded dimensionless temperature fraction (0, 1).
        return torch.sigmoid(self.net(normalized))

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return AMBIENT_C + (ROOT_C - AMBIENT_C) * self.forward_theta(coordinates)


def heat_equation_residual(model: nn.Module, coordinates: torch.Tensor,
                           alpha: float = ALPHA) -> torch.Tensor:
    """Physical-coordinate residual theta_t - alpha * laplacian(theta)."""
    coords = coordinates.detach().clone().requires_grad_(True)
    theta = model.forward_theta(coords)
    grad = torch.autograd.grad(
        theta, coords, torch.ones_like(theta),
        create_graph=True, retain_graph=True
    )[0]
    theta_t = grad[:, 3:4]
    second = []
    for axis in range(3):
        first = grad[:, axis:axis + 1]
        second_axis = torch.autograd.grad(
            first, coords, torch.ones_like(first),
            create_graph=True, retain_graph=True
        )[0][:, axis:axis + 1]
        second.append(second_axis)
    return theta_t - alpha * (second[0] + second[1] + second[2])


def load_model(checkpoint: str | Path):
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"PINN checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location=DEVICE, weights_only=False)
    model = HeatPINN().to(DEVICE)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def predict_temperature(model: nn.Module, points):
    array = np.asarray(points, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 4:
        raise ValueError("points must be an Nx4 array of [x, y, z, t]")
    with torch.no_grad():
        tensor = torch.as_tensor(array, dtype=torch.float32, device=DEVICE)
        return model(tensor).squeeze(-1).cpu().numpy().tolist()


def checkpoint_metadata(payload: dict) -> dict:
    return {
        "trained": True,
        "device": payload.get("device", "unknown"),
        "epochs": payload.get("epochs", 0),
        "alpha_assumed": payload.get("alpha", ALPHA),
        "training_losses": payload.get("loss_history", []),
        "validation": payload.get("validation", {}),
        "data_source": "synthetic initial and boundary conditions; no measured sensor dataset",
        "assumptions": payload.get("assumptions", "Synthetic demonstration conditions."),
    }
