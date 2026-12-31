"""2D vorticity calculation and verified showcase export for Module 4."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.interpolate import griddata

from src.fluid_flow.config import FluidFlowConfig, load_config
from src.fluid_flow.data_loader import load_cylinder_wake_mat, to_device_tensors
from src.fluid_flow.evaluate import _relative_l2, _resolve_model_and_physics
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.physics import _grad, predict_velocity_and_pressure


def compute_vorticity_from_points(
    x: np.ndarray,
    y: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid_nx: int = 100,
    grid_ny: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute 2D spanwise vorticity omega_z = dv/dx - du/dy from spatial velocity samples.

    Verifies whether (x, y) forms a complete Cartesian grid (sorting by (y, x) rather
    than assuming input ordering). Falls back to linear interpolation onto a regular
    grid if the input coordinates are unstructured.

    Returns:
        (ux_1d, uy_1d, omega_z_grid) where omega_z_grid has shape (len(uy_1d), len(ux_1d)).
    """
    x_1d = np.asarray(x, dtype=np.float64).ravel()
    y_1d = np.asarray(y, dtype=np.float64).ravel()
    u_1d = np.asarray(u, dtype=np.float64).ravel()
    v_1d = np.asarray(v, dtype=np.float64).ravel()

    if not (x_1d.shape == y_1d.shape == u_1d.shape == v_1d.shape):
        raise ValueError("x, y, u, and v must have identical shapes.")

    ux = np.unique(np.round(x_1d, 6))
    uy = np.unique(np.round(y_1d, 6))

    if ux.size >= 2 and uy.size >= 2 and ux.size * uy.size == x_1d.size:
        order = np.lexsort((np.round(x_1d, 6), np.round(y_1d, 6)))
        x_sorted = x_1d[order].reshape(uy.size, ux.size)
        y_sorted = y_1d[order].reshape(uy.size, ux.size)
        u_grid = u_1d[order].reshape(uy.size, ux.size)
        v_grid = v_1d[order].reshape(uy.size, ux.size)

        ux_exact = x_sorted[0, :]
        uy_exact = y_sorted[:, 0]
        dv_dx = np.gradient(v_grid, ux_exact, axis=1)
        du_dy = np.gradient(u_grid, uy_exact, axis=0)
        return ux_exact, uy_exact, dv_dx - du_dy

    # Unstructured / scattered fallback via linear interpolation onto regular grid
    ux_reg = np.linspace(float(x_1d.min()), float(x_1d.max()), grid_nx)
    uy_reg = np.linspace(float(y_1d.min()), float(y_1d.max()), grid_ny)
    gx, gy = np.meshgrid(ux_reg, uy_reg)
    pts = np.column_stack([x_1d, y_1d])
    u_grid = griddata(pts, u_1d, (gx, gy), method="linear")
    v_grid = griddata(pts, v_1d, (gx, gy), method="linear")
    dv_dx = np.gradient(v_grid, ux_reg, axis=1)
    du_dy = np.gradient(u_grid, uy_reg, axis=0)
    return ux_reg, uy_reg, dv_dx - du_dy


def compute_pinn_vorticity(
    model: CylinderPINN,
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
) -> np.ndarray:
    """Compute exact autograd vorticity omega_z = dv/dx - du/dy from a CylinderPINN."""
    u, v, _ = predict_velocity_and_pressure(model, x, y, t)
    dv_dx = _grad(v, x)
    du_dy = _grad(u, y)
    omega_z = dv_dx - du_dy
    return omega_z.detach().cpu().numpy().ravel()


def generate_vorticity_payload(
    cfg: FluidFlowConfig,
    checkpoint_path: str | Path,
    batch_size: int = 2500,
) -> dict[str, Any]:
    """Generate verified reference and PINN vorticity fields for reserved snapshots and temporal trend."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")

    device = cfg.resolve_device()
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    model_cfg, physics_cfg = _resolve_model_and_physics(ckpt, cfg)

    model = CylinderPINN(
        lb=ckpt["lb"],
        ub=ckpt["ub"],
        hidden_layers=model_cfg.hidden_layers,
        hidden_units=model_cfg.hidden_units,
        activation=model_cfg.activation,
        formulation=physics_cfg.formulation,
        lambda1=physics_cfg.lambda1,
        lambda2=physics_cfg.lambda2,
        inverse_problem=physics_cfg.inverse_problem,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = load_cylinder_wake_mat(cfg.data.mat_path)
    reserved = list(cfg.data.reserved_eval_snapshots)

    snapshots_out: list[dict[str, Any]] = []
    ux_ref: list[float] | None = None
    uy_ref: list[float] | None = None

    for t_idx in reserved:
        sl = slice(t_idx, ds.total_points, ds.n_time)
        x_np, y_np, t_np = ds.x[sl], ds.y[sl], ds.t[sl]
        u_true, v_true = ds.u[sl], ds.v[sl]

        ux, uy, omega_ref_grid = compute_vorticity_from_points(x_np, y_np, u_true, v_true)
        if ux_ref is None:
            ux_ref = [round(float(v), 4) for v in ux]
            uy_ref = [round(float(v), 4) for v in uy]

        omega_pinn_chunks = []
        for start in range(0, ds.n_spatial, batch_size):
            end = min(start + batch_size, ds.n_spatial)
            xb, yb, tb = to_device_tensors(
                x_np[start:end], y_np[start:end], t_np[start:end],
                device=device, requires_grad=True,
            )
            omega_pinn_chunks.append(compute_pinn_vorticity(model, xb, yb, tb))

        omega_pinn_1d = np.concatenate(omega_pinn_chunks)
        order = np.lexsort((np.round(x_np.ravel(), 6), np.round(y_np.ravel(), 6)))
        omega_pinn_grid = omega_pinn_1d[order].reshape(uy.size, ux.size)

        rel_l2_omega = _relative_l2(omega_pinn_grid, omega_ref_grid)
        snapshots_out.append({
            "index": int(t_idx),
            "time": round(float(t_np[0, 0]), 2),
            "maxAbsOmegaRef": round(float(np.max(np.abs(omega_ref_grid))), 4),
            "maxAbsOmegaPinn": round(float(np.max(np.abs(omega_pinn_grid))), 4),
            "relL2Omega": round(float(rel_l2_omega), 4),
            "omegaRef": np.round(omega_ref_grid, 4).tolist(),
            "omegaPinn": np.round(omega_pinn_grid, 4).tolist(),
        })

    # Temporal max |omega_z(t)| trend across all 200 snapshots (every 4th snapshot = 50 points)
    temporal_trend: list[dict[str, float | int]] = []
    trend_indices = sorted(set(list(range(0, ds.n_time, 4)) + reserved))
    for t_idx in trend_indices:
        sl = slice(t_idx, ds.total_points, ds.n_time)
        x_np, y_np, t_np = ds.x[sl], ds.y[sl], ds.t[sl]
        _, _, omega_ref_grid = compute_vorticity_from_points(x_np, y_np, ds.u[sl], ds.v[sl])

        omega_pinn_chunks = []
        for start in range(0, ds.n_spatial, batch_size):
            end = min(start + batch_size, ds.n_spatial)
            xb, yb, tb = to_device_tensors(
                x_np[start:end], y_np[start:end], t_np[start:end],
                device=device, requires_grad=True,
            )
            omega_pinn_chunks.append(compute_pinn_vorticity(model, xb, yb, tb))
        omega_pinn_1d = np.concatenate(omega_pinn_chunks)

        temporal_trend.append({
            "index": int(t_idx),
            "time": round(float(t_np[0, 0]), 2),
            "maxAbsOmegaRef": round(float(np.max(np.abs(omega_ref_grid))), 4),
            "maxAbsOmegaPinn": round(float(np.max(np.abs(omega_pinn_1d))), 4),
        })

    return {
        "checkpoint": str(checkpoint_path).replace("\\", "/"),
        "grid": {"nx": len(ux_ref or []), "ny": len(uy_ref or []), "x": ux_ref or [], "y": uy_ref or []},
        "snapshots": snapshots_out,
        "temporalTrend": temporal_trend,
    }


if __name__ == "__main__":
    cfg = load_config("configs/fluid_flow.yaml")
    payload = generate_vorticity_payload(
        cfg, "checkpoints/fluid_flow/pinn_cylinder_lbfgs_finetuned.pt"
    )
    out_path = Path("showcase/src/data/vorticityData.json")
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")
