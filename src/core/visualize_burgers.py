"""
Diagnostic Plotting & Report Export for 1D Viscous Burgers' PINN
Module 1 — Core PINN + Burgers Validation (AeroTwin)
Author: Sufia Nasreen (Team Lead, Group 38)
"""

import json
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

from burgers_pinn import BurgersPINN, train_burgers_pinn
from evaluate_burgers import analytical_ic_decay_reference, evaluate_model


def generate_burgers_diagnostics(
    model: BurgersPINN,
    output_dir: str = "outputs/burgers",
    nu: float = 0.01 / np.pi,
    nx: int = 101,
    nt: int = 21,
) -> dict:
    """Save spacetime heatmaps, time-slice profiles, and validation metrics."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    x_lin = np.linspace(-1.0, 1.0, nx)
    t_lin = np.linspace(0.0, 1.0, nt)
    X, T = np.meshgrid(x_lin, t_lin)

    u_exact = analytical_ic_decay_reference(X, T, nu=nu)

    with torch.no_grad():
        x_tensor = torch.tensor(X.reshape(-1, 1), dtype=torch.float32)
        t_tensor = torch.tensor(T.reshape(-1, 1), dtype=torch.float32)
        u_pred = model(x_tensor, t_tensor).numpy().reshape(X.shape)

    abs_err = np.abs(u_pred - u_exact)

    # 1. Spacetime comparison heatmap
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    panels = [
        (u_exact, "Exact (Cole-Hopf)", "RdBu_r"),
        (u_pred, "PINN Prediction", "RdBu_r"),
        (abs_err, "Absolute Error |u_pred - u_exact|", "magma"),
    ]
    for ax, (field, title, cmap) in zip(axes, panels):
        im = ax.pcolormesh(T, X, field, shading="auto", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("Time t")
        ax.set_ylabel("Space x")
        fig.colorbar(im, ax=ax)

    fig.savefig(out_path / "burgers_spacetime_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Time-slice profiles at t = 0.25, 0.50, 0.75
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
    for ax, target_t in zip(axes, [0.25, 0.50, 0.75]):
        t_idx = int(np.argmin(np.abs(t_lin - target_t)))
        ax.plot(x_lin, u_exact[t_idx], "k-", linewidth=2, label="Exact")
        ax.plot(x_lin, u_pred[t_idx], "r--", linewidth=1.8, label="PINN")
        ax.set_title(f"Slice at t = {t_lin[t_idx]:.2f}")
        ax.set_xlabel("x")
        ax.set_ylabel("u(x, t)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig.savefig(out_path / "burgers_time_slices.png", dpi=150)
    plt.close(fig)

    # 3. Export metrics JSON
    metrics = evaluate_model(model, nu=nu, nx=nx, nt=nt)
    metrics["artifacts"] = [
        str(out_path / "burgers_spacetime_comparison.png"),
        str(out_path / "burgers_time_slices.png"),
    ]
    with open(out_path / "burgers_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    pinn_model = train_burgers_pinn(epochs=1000)
    summary = generate_burgers_diagnostics(pinn_model)
    print(json.dumps(summary, indent=2))
