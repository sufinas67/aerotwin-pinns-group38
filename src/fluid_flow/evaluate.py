"""Evaluation and visualization utilities for Module 4: Fluid Flow PINN."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.fluid_flow.config import FluidFlowConfig, load_config
from src.fluid_flow.data_loader import load_cylinder_wake_mat, to_device_tensors
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.physics import predict_velocity_and_pressure


def _relative_l2(pred: np.ndarray, target: np.ndarray) -> float:
    denom = float(np.linalg.norm(target))
    if denom < 1e-12:
        return float(np.linalg.norm(pred - target))
    return float(np.linalg.norm(pred - target) / denom)


def evaluate_checkpoint(
    cfg: FluidFlowConfig,
    checkpoint_path: str | Path,
    snapshot_index: int = 100,
    batch_size: int = 2500,
) -> dict[str, float]:
    """Evaluate a trained CylinderPINN checkpoint against a wake snapshot and save plots."""
    device = cfg.resolve_device()
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    dataset = load_cylinder_wake_mat(cfg.data.mat_path)
    model = CylinderPINN(
        lb=ckpt["lb"],
        ub=ckpt["ub"],
        hidden_layers=cfg.model.hidden_layers,
        hidden_units=cfg.model.hidden_units,
        activation=cfg.model.activation,
        formulation=cfg.physics.formulation,
        lambda1=cfg.physics.lambda1,
        lambda2=cfg.physics.lambda2,
        inverse_problem=cfg.physics.inverse_problem,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n_s = dataset.n_spatial
    t_idx = max(0, min(snapshot_index, dataset.n_time - 1))
    sl = slice(t_idx, dataset.total_points, dataset.n_time)

    x_np, y_np, t_np = dataset.x[sl], dataset.y[sl], dataset.t[sl]
    u_true, v_true, p_true = dataset.u[sl], dataset.v[sl], dataset.p[sl]

    u_preds, v_preds, p_preds = [], [], []
    for start in range(0, n_s, batch_size):
        end = min(start + batch_size, n_s)
        xb, yb, tb = to_device_tensors(
            x_np[start:end],
            y_np[start:end],
            t_np[start:end],
            device=device,
            requires_grad=(cfg.physics.formulation == "streamfunction"),
        )
        up, vp, pp = predict_velocity_and_pressure(model, xb, yb, tb)
        u_preds.append(up.detach().cpu().numpy())
        v_preds.append(vp.detach().cpu().numpy())
        p_preds.append(pp.detach().cpu().numpy())

    u_pred = np.vstack(u_preds)
    v_pred = np.vstack(v_preds)
    p_pred = np.vstack(p_preds)

    # Pressure is defined up to an additive constant in incompressible Navier-Stokes
    p_pred_centered = p_pred - p_pred.mean()
    p_true_centered = p_true - p_true.mean()

    metrics = {
        "rel_l2_u": _relative_l2(u_pred, u_true),
        "rel_l2_v": _relative_l2(v_pred, v_true),
        "rel_l2_p_centered": _relative_l2(p_pred_centered, p_true_centered),
    }

    results_dir = Path(cfg.training.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), sharex=True, sharey=True)

    columns = [
        ("u", u_true.ravel(), u_pred.ravel()),
        ("v", v_true.ravel(), v_pred.ravel()),
        ("p (centered)", p_true_centered.ravel(), p_pred_centered.ravel()),
    ]
    x_flat = x_np.ravel()
    y_flat = y_np.ravel()

    for col_idx, (name, truth, pred) in enumerate(columns):
        vmin = float(min(truth.min(), pred.min()))
        vmax = float(max(truth.max(), pred.max()))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        levels = np.linspace(vmin, vmax, 41)
        err = np.abs(pred - truth)

        cf_true = axes[0, col_idx].tricontourf(
            x_flat, y_flat, truth, levels=levels, cmap="RdBu_r"
        )
        fig.colorbar(cf_true, ax=axes[0, col_idx])
        axes[0, col_idx].set_title(f"Ground Truth {name}")

        cf_pred = axes[1, col_idx].tricontourf(
            x_flat, y_flat, pred, levels=levels, cmap="RdBu_r"
        )
        fig.colorbar(cf_pred, ax=axes[1, col_idx])
        axes[1, col_idx].set_title(f"Predicted {name}")

        cf_err = axes[2, col_idx].tricontourf(
            x_flat, y_flat, err, levels=40, cmap="viridis"
        )
        fig.colorbar(cf_err, ax=axes[2, col_idx])
        axes[2, col_idx].set_title(f"|Error| {name}")
        axes[2, col_idx].set_xlabel("x")

    for row_idx in range(3):
        axes[row_idx, 0].set_ylabel("y")

    fig.suptitle(f"2D Cylinder Wake Comparison (Snapshot {t_idx}, t={float(t_np[0, 0]):.1f})", fontsize=13)
    fig.tight_layout()
    fig.savefig(results_dir / f"wake_snapshot_{t_idx}_comparison.png", dpi=150)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Module 4 Fluid Flow PINN.")
    parser.add_argument("--config", default="configs/fluid_flow.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/fluid_flow/pinn_cylinder.pt")
    parser.add_argument("--snapshot", type=int, default=100)
    args = parser.parse_args()
    out = evaluate_checkpoint(load_config(args.config), args.checkpoint, args.snapshot)
    print(out)
