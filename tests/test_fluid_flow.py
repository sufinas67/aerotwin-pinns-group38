"""Unit and physics verification tests for Module 4 (Fluid Flow PINN)."""

from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch

from src.fluid_flow.config import DomainConfig, LossWeightsConfig, load_config
from src.fluid_flow.data_loader import inspect_dataset, load_cylinder_wake_mat
from src.fluid_flow.losses import compute_total_loss
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.physics import compute_navier_stokes_residuals
from src.fluid_flow.sampler import (
    sample_collocation_points,
    sample_cylinder_boundary_points,
    sample_training_points,
)


def _write_synthetic_wake_mat(path: Path, n_spatial: int = 25, n_time: int = 6) -> None:
    rng = np.random.default_rng(0)
    x_star = np.column_stack(
        [
            rng.uniform(1.0, 8.0, size=n_spatial),
            rng.uniform(-2.0, 2.0, size=n_spatial),
        ]
    )
    t_arr = np.linspace(0.0, 1.0, n_time).reshape(-1, 1)
    u_star = rng.normal(size=(n_spatial, 2, n_time))
    p_star = rng.normal(size=(n_spatial, n_time))
    scipy.io.savemat(
        str(path),
        {"X_star": x_star, "t": t_arr, "U_star": u_star, "p_star": p_star},
    )


def test_load_config() -> None:
    cfg = load_config("configs/fluid_flow.yaml")
    assert cfg.physics.reynolds_number == pytest.approx(100.0)
    assert cfg.physics.lambda1 == pytest.approx(1.0)
    assert cfg.physics.lambda2 == pytest.approx(0.01)
    assert cfg.physics.formulation == "streamfunction"
    assert cfg.domain.x_min < cfg.domain.x_max


def test_data_loader_synthetic_mat(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=25, n_time=6)

    ds = load_cylinder_wake_mat(mat_file)
    assert ds.n_spatial == 25
    assert ds.n_time == 6
    assert ds.total_points == 150
    assert ds.x.shape == (150, 1)
    assert ds.p.shape == (150, 1)

    summary = inspect_dataset(ds)
    assert summary["total_points"] == 150
    assert set(summary["stats"].keys()) == {"x", "y", "t", "u", "v", "p"}


def test_data_loader_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cylinder_wake_mat(tmp_path / "missing.mat")


def test_samplers_shapes_and_bounds(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=20, n_time=5)
    ds = load_cylinder_wake_mat(mat_file)
    device = torch.device("cpu")

    x_tr, y_tr, t_tr, u_tr, v_tr = sample_training_points(ds, 32, device=device, seed=1)
    assert x_tr.shape == (32, 1)
    assert u_tr.shape == (32, 1)
    assert v_tr.shape == (32, 1)

    domain = DomainConfig()
    x_c, y_c, t_c = sample_collocation_points(domain, 64, device=device, seed=2)
    assert x_c.shape == (64, 1)
    assert x_c.requires_grad and y_c.requires_grad and t_c.requires_grad
    assert torch.all((x_c >= domain.x_min) & (x_c <= domain.x_max))
    assert torch.all((y_c >= domain.y_min) & (y_c <= domain.y_max))
    assert torch.all((t_c >= domain.t_min) & (t_c <= domain.t_max))

    x_b, y_b, t_b, u_b, v_b = sample_cylinder_boundary_points(
        40, domain.t_min, domain.t_max, device=device, radius=0.5, seed=3
    )
    radii = torch.sqrt(x_b**2 + y_b**2)
    assert torch.allclose(radii, torch.full_like(radii, 0.5), atol=1e-5)
    assert torch.all(u_b == 0.0) and torch.all(v_b == 0.0)


def test_streamfunction_continuity_is_exact() -> None:
    model = CylinderPINN(
        lb=(1.0, -2.0, 0.0),
        ub=(8.0, 2.0, 19.9),
        hidden_layers=3,
        hidden_units=16,
        formulation="streamfunction",
    )
    x = torch.linspace(1.5, 7.5, 16).view(-1, 1).requires_grad_(True)
    y = torch.linspace(-1.5, 1.5, 16).view(-1, 1).requires_grad_(True)
    t = torch.linspace(0.5, 10.0, 16).view(-1, 1).requires_grad_(True)

    fields = compute_navier_stokes_residuals(model, x, y, t)
    assert torch.allclose(fields.r_c, torch.zeros_like(fields.r_c), atol=1e-5)


def test_navier_stokes_exact_analytical_poiseuille() -> None:
    """Verify autograd PDE residuals vanish on an exact steady Poiseuille solution."""
    class _ExactPoiseuille(torch.nn.Module):
        formulation = "primitive"
        lambda1 = torch.tensor(1.0)
        lambda2 = torch.tensor(0.01)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
        ) -> torch.Tensor:
            # u(y) = 1 - y^2, v = 0, p(x) = -2 * nu * x => u_xx = -2, p_x = -2*nu => r_u = 0
            u = 1.0 - y**2
            v = torch.zeros_like(x)
            p = -2.0 * self.lambda2 * x
            return torch.cat([u, v, p], dim=1)

    x = torch.linspace(1.0, 5.0, 12).view(-1, 1).requires_grad_(True)
    y = torch.linspace(-1.0, 1.0, 12).view(-1, 1).requires_grad_(True)
    t = torch.linspace(0.0, 2.0, 12).view(-1, 1).requires_grad_(True)

    fields = compute_navier_stokes_residuals(_ExactPoiseuille(), x, y, t)  # type: ignore[arg-type]
    assert torch.allclose(fields.r_c, torch.zeros_like(fields.r_c), atol=1e-6)
    assert torch.allclose(fields.r_u, torch.zeros_like(fields.r_u), atol=1e-6)
    assert torch.allclose(fields.r_v, torch.zeros_like(fields.r_v), atol=1e-6)


def test_loss_backward_step_on_available_device() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CylinderPINN(
        lb=(1.0, -2.0, 0.0),
        ub=(8.0, 2.0, 19.9),
        hidden_layers=3,
        hidden_units=16,
        formulation="streamfunction",
    ).to(device)

    x_d = torch.rand(16, 1, device=device) * 7.0 + 1.0
    y_d = torch.rand(16, 1, device=device) * 4.0 - 2.0
    t_d = torch.rand(16, 1, device=device) * 19.9
    u_d = torch.zeros(16, 1, device=device)
    v_d = torch.zeros(16, 1, device=device)

    x_c, y_c, t_c = sample_collocation_points(DomainConfig(), 32, device=device, seed=5)
    loss, metrics = compute_total_loss(
        model, LossWeightsConfig(), x_d, y_d, t_d, u_d, v_d, x_c, y_c, t_c
    )
    loss.backward()

    assert np.isfinite(metrics["loss_total"])
    assert any(p.grad is not None for p in model.parameters())
