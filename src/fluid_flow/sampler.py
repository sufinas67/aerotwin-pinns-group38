"""Collocation, training data, boundary, and initial condition samplers."""

import numpy as np
import torch

from src.fluid_flow.config import DomainConfig
from src.fluid_flow.data_loader import CylinderWakeDataset, to_device_tensors


def sample_training_points(
    dataset: CylinderWakeDataset,
    n_samples: int,
    device: torch.device,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Uniformly sample sparse (x, y, t, u, v) observations from the wake dataset."""
    if n_samples <= 0 or n_samples > dataset.total_points:
        raise ValueError(
            f"n_samples must be in [1, {dataset.total_points}], got {n_samples}"
        )
    rng = np.random.default_rng(seed)
    idx = rng.choice(dataset.total_points, size=n_samples, replace=False)
    return to_device_tensors(
        dataset.x[idx],
        dataset.y[idx],
        dataset.t[idx],
        dataset.u[idx],
        dataset.v[idx],
        device=device,
        requires_grad=False,
    )


def sample_collocation_points(
    domain: DomainConfig,
    n_samples: int,
    device: torch.device,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample interior spatio-temporal collocation points (x, y, t) with autograd enabled."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    rng = np.random.default_rng(seed)
    # Stratified Latin-Hypercube-style 1D permutation per axis for better domain coverage
    u_x = (np.arange(n_samples, dtype=np.float32) + rng.random(n_samples, dtype=np.float32)) / n_samples
    u_y = (np.arange(n_samples, dtype=np.float32) + rng.random(n_samples, dtype=np.float32)) / n_samples
    u_t = (np.arange(n_samples, dtype=np.float32) + rng.random(n_samples, dtype=np.float32)) / n_samples

    rng.shuffle(u_x)
    rng.shuffle(u_y)
    rng.shuffle(u_t)

    x = (domain.x_min + (domain.x_max - domain.x_min) * u_x).reshape(-1, 1)
    y = (domain.y_min + (domain.y_max - domain.y_min) * u_y).reshape(-1, 1)
    t = (domain.t_min + (domain.t_max - domain.t_min) * u_t).reshape(-1, 1)

    return to_device_tensors(x, y, t, device=device, requires_grad=True)


def sample_cylinder_boundary_points(
    n_samples: int,
    t_min: float,
    t_max: float,
    device: torch.device,
    radius: float = 0.5,
    center: tuple[float, float] = (0.0, 0.0),
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample no-slip points (u=0, v=0) on a circular cylinder boundary of diameter D=2*radius."""
    if n_samples <= 0:
        raise ValueError(f"n_samples must be positive, got {n_samples}")

    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, 1)).astype(np.float32)
    x = (center[0] + radius * np.cos(theta)).astype(np.float32)
    y = (center[1] + radius * np.sin(theta)).astype(np.float32)
    t = rng.uniform(t_min, t_max, size=(n_samples, 1)).astype(np.float32)
    zeros = np.zeros((n_samples, 1), dtype=np.float32)

    return to_device_tensors(x, y, t, zeros, zeros, device=device, requires_grad=False)
