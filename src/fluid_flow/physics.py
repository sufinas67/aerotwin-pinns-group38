"""2D incompressible Navier-Stokes PDE residuals via PyTorch autograd."""

from dataclasses import dataclass

import torch

from src.fluid_flow.model import CylinderPINN


@dataclass(frozen=True)
class NavierStokesFields:
    """Predicted flow fields and governing PDE residuals."""

    u: torch.Tensor
    v: torch.Tensor
    p: torch.Tensor
    r_u: torch.Tensor   # x-momentum residual
    r_v: torch.Tensor   # y-momentum residual
    r_c: torch.Tensor   # continuity residual (u_x + v_y)


def _grad(output: torch.Tensor, wrt: torch.Tensor) -> torch.Tensor:
    """Compute scalar-field derivative d(output)/d(wrt) retaining computation graph."""
    if not output.requires_grad:
        return torch.zeros_like(wrt)
    g = torch.autograd.grad(
        output,
        wrt,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True,
        allow_unused=True,
    )[0]
    return g if g is not None else torch.zeros_like(wrt)


def predict_velocity_and_pressure(
    model: CylinderPINN, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate (u, v, p) from the PINN, using streamfunction derivatives if configured."""
    out = model(x, y, t)
    if model.formulation == "streamfunction":
        psi = out[:, 0:1]
        p = out[:, 1:2]
        u = _grad(psi, y)
        v = -_grad(psi, x)
        return u, v, p

    u = out[:, 0:1]
    v = out[:, 1:2]
    p = out[:, 2:3]
    return u, v, p


def compute_navier_stokes_residuals(
    model: CylinderPINN, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
) -> NavierStokesFields:
    """
    Compute 2D incompressible Navier-Stokes residuals:
        r_c = u_x + v_y = 0
        r_u = u_t + lambda1 * (u * u_x + v * u_y) + p_x - lambda2 * (u_xx + u_yy) = 0
        r_v = v_t + lambda1 * (u * v_x + v * v_y) + p_y - lambda2 * (v_xx + v_yy) = 0
    """
    u, v, p = predict_velocity_and_pressure(model, x, y, t)

    u_x = _grad(u, x)
    u_y = _grad(u, y)
    u_t = _grad(u, t)
    u_xx = _grad(u_x, x)
    u_yy = _grad(u_y, y)

    v_x = _grad(v, x)
    v_y = _grad(v, y)
    v_t = _grad(v, t)
    v_xx = _grad(v_x, x)
    v_yy = _grad(v_y, y)

    p_x = _grad(p, x)
    p_y = _grad(p, y)

    lam1 = model.lambda1
    lam2 = model.lambda2

    r_c = u_x + v_y
    r_u = u_t + lam1 * (u * u_x + v * u_y) + p_x - lam2 * (u_xx + u_yy)
    r_v = v_t + lam1 * (u * v_x + v * v_y) + p_y - lam2 * (v_xx + v_yy)

    return NavierStokesFields(u=u, v=v, p=p, r_u=r_u, r_v=r_v, r_c=r_c)
