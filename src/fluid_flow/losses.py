"""Composite physics-informed loss functions for Module 4."""

import torch
import torch.nn.functional as F

from src.fluid_flow.config import LossWeightsConfig
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.physics import (
    compute_navier_stokes_residuals,
    predict_velocity_and_pressure,
)


def compute_data_loss(
    model: CylinderPINN,
    x_data: torch.Tensor,
    y_data: torch.Tensor,
    t_data: torch.Tensor,
    u_data: torch.Tensor,
    v_data: torch.Tensor,
) -> torch.Tensor:
    """Compute MSE velocity data loss on (u, v) observations."""
    if model.formulation == "streamfunction":
        x_d = x_data.detach().requires_grad_(True)
        y_d = y_data.detach().requires_grad_(True)
        t_d = t_data.detach().requires_grad_(True)
    else:
        x_d, y_d, t_d = x_data, y_data, t_data

    u_pred, v_pred, _ = predict_velocity_and_pressure(model, x_d, y_d, t_d)
    return F.mse_loss(u_pred, u_data) + F.mse_loss(v_pred, v_data)


def compute_pde_loss(
    model: CylinderPINN,
    x_col: torch.Tensor,
    y_col: torch.Tensor,
    t_col: torch.Tensor,
) -> torch.Tensor:
    """Compute MSE 2D Navier-Stokes PDE residual loss on collocation points."""
    fields = compute_navier_stokes_residuals(model, x_col, y_col, t_col)
    loss_pde = (
        F.mse_loss(fields.r_u, torch.zeros_like(fields.r_u))
        + F.mse_loss(fields.r_v, torch.zeros_like(fields.r_v))
    )
    if model.formulation == "primitive":
        loss_pde = loss_pde + F.mse_loss(fields.r_c, torch.zeros_like(fields.r_c))
    return loss_pde


def compute_total_loss(
    model: CylinderPINN,
    weights: LossWeightsConfig,
    x_data: torch.Tensor,
    y_data: torch.Tensor,
    t_data: torch.Tensor,
    u_data: torch.Tensor,
    v_data: torch.Tensor,
    x_col: torch.Tensor,
    y_col: torch.Tensor,
    t_col: torch.Tensor,
    bc_batch: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted data, Navier-Stokes PDE residual, and optional boundary losses."""
    loss_data = compute_data_loss(model, x_data, y_data, t_data, u_data, v_data)
    loss_pde = compute_pde_loss(model, x_col, y_col, t_col)

    total = weights.data * loss_data + weights.pde * loss_pde
    loss_bc_val = 0.0

    if bc_batch is not None and weights.boundary > 0.0:
        x_b, y_b, t_b, u_b, v_b = bc_batch
        loss_bc = compute_data_loss(model, x_b, y_b, t_b, u_b, v_b)
        total = total + weights.boundary * loss_bc
        loss_bc_val = float(loss_bc.detach().item())

    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_data": float(loss_data.detach().item()),
        "loss_pde": float(loss_pde.detach().item()),
        "loss_bc": loss_bc_val,
    }
    return total, metrics
