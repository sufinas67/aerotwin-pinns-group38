"""
Error Evaluation & Validation for 1D Viscous Burgers' PINN
Module 1 — Core PINN + Burgers Validation (AeroTwin)
Author: Sufia Nasreen (Team Lead, Group 38)
"""

import json
from pathlib import Path
import numpy as np
import torch

from burgers_pinn import BurgersPINN, train_burgers_pinn


def analytical_ic_decay_reference(x: np.ndarray, t: np.ndarray, nu: float = 0.01 / np.pi, n_terms: int = 80) -> np.ndarray:
    """
    Cole-Hopf series approximation for 1D viscous Burgers' equation
    with u(x, 0) = -sin(pi * x) on x in [-1, 1], u(-1, t) = u(1, t) = 0.
    """
    # Gauss-Hermite quadrature for Cole-Hopf integral
    nodes, weights = np.polynomial.hermite.hermgauss(n_terms)
    u_exact = np.zeros_like(x, dtype=np.float64)

    for idx in np.ndindex(x.shape):
        xi = float(x[idx])
        ti = float(t[idx])
        if ti <= 1e-12:
            u_exact[idx] = -np.sin(np.pi * xi)
            continue

        eta = np.sqrt(4.0 * nu * ti) * nodes
        y = xi - eta
        f_val = np.exp(-np.cos(np.pi * y) / (2.0 * np.pi * nu))

        num = np.sum(weights * ((xi - y) / ti) * f_val)
        den = np.sum(weights * f_val)
        u_exact[idx] = num / den

    return u_exact


def evaluate_model(model: BurgersPINN, nu: float = 0.01 / np.pi, nx: int = 101, nt: int = 21) -> dict:
    """Compute relative L2 error, RMSE, and max absolute error across the spacetime grid."""
    x_lin = np.linspace(-1.0, 1.0, nx)
    t_lin = np.linspace(0.0, 1.0, nt)
    X, T = np.meshgrid(x_lin, t_lin)

    u_ref = analytical_ic_decay_reference(X, T, nu=nu)

    with torch.no_grad():
        x_tensor = torch.tensor(X.reshape(-1, 1), dtype=torch.float32)
        t_tensor = torch.tensor(T.reshape(-1, 1), dtype=torch.float32)
        u_pred = model(x_tensor, t_tensor).numpy().reshape(X.shape)

    diff = u_pred - u_ref
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(u_ref))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    max_err = float(np.max(np.abs(diff)))

    metrics = {
        "module": "Module 1 - Core PINN + Burgers Validation",
        "viscosity_nu": nu,
        "grid_shape": [nt, nx],
        "relative_l2_error": round(rel_l2, 6),
        "rmse": round(rmse, 6),
        "max_abs_error": round(max_err, 6),
    }
    return metrics


if __name__ == "__main__":
    trained_model = train_burgers_pinn(epochs=1000)
    results = evaluate_model(trained_model)
    print(json.dumps(results, indent=2))
