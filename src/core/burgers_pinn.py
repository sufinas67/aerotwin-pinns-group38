"""
1D Viscous Burgers' Equation Physics-Informed Neural Network (PINN)
Module 1 — Core PINN + Burgers Validation (AeroTwin)
Author: Sufia Nasreen (Team Lead, Group 38)
"""

import numpy as np
import torch
import torch.nn as nn


class BurgersPINN(nn.Module):
    """Fully connected neural network approximating u(x, t)."""

    def __init__(self, layers=(2, 32, 32, 32, 1)):
        super().__init__()
        modules = []
        for i in range(len(layers) - 2):
            modules.append(nn.Linear(layers[i], layers[i + 1]))
            modules.append(nn.Tanh())
        modules.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([x, t], dim=1)
        return self.net(inputs)


def pde_residual(model: BurgersPINN, x: torch.Tensor, t: torch.Tensor, nu: float) -> torch.Tensor:
    """Compute Burgers' PDE residual: u_t + u * u_x - nu * u_xx = 0."""
    x.requires_grad_(True)
    t.requires_grad_(True)
    u = model(x, t)

    u_t = torch.autograd.grad(u, t, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_x = torch.autograd.grad(u, x, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    u_xx = torch.autograd.grad(u_x, x, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]

    return u_t + u * u_x - nu * u_xx


def generate_training_points(n_ic: int = 100, n_bc: int = 100, n_f: int = 2000, seed: int = 42):
    """Sample initial, boundary, and interior collocation points on [-1, 1] x [0, 1]."""
    rng = np.random.default_rng(seed)

    # Initial condition: t = 0, u(x, 0) = -sin(pi * x)
    x_ic = rng.uniform(-1.0, 1.0, (n_ic, 1))
    t_ic = np.zeros((n_ic, 1))
    u_ic = -np.sin(np.pi * x_ic)

    # Boundary conditions: x = -1 and x = 1, u = 0
    t_bc = rng.uniform(0.0, 1.0, (n_bc, 1))
    x_bc = np.where(rng.random((n_bc, 1)) < 0.5, -1.0, 1.0)
    u_bc = np.zeros((n_bc, 1))

    # Interior collocation points
    x_f = rng.uniform(-1.0, 1.0, (n_f, 1))
    t_f = rng.uniform(0.0, 1.0, (n_f, 1))

    to_tensor = lambda arr: torch.tensor(arr, dtype=torch.float32)
    return (
        to_tensor(x_ic), to_tensor(t_ic), to_tensor(u_ic),
        to_tensor(x_bc), to_tensor(t_bc), to_tensor(u_bc),
        to_tensor(x_f), to_tensor(t_f),
    )


def train_burgers_pinn(epochs: int = 1000, lr: float = 1e-3, nu: float = 0.01 / np.pi):
    """Train the 1D Burgers' PINN with combined IC, BC, and PDE physics losses."""
    torch.manual_seed(42)
    model = BurgersPINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    x_ic, t_ic, u_ic, x_bc, t_bc, u_bc, x_f, t_f = generate_training_points()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()

        loss_ic = mse(model(x_ic, t_ic), u_ic)
        loss_bc = mse(model(x_bc, t_bc), u_bc)
        f_pred = pde_residual(model, x_f, t_f, nu=nu)
        loss_pde = torch.mean(f_pred ** 2)

        loss = loss_ic + loss_bc + loss_pde
        loss.backward()
        optimizer.step()

        if epoch % 250 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d} | Total Loss: {loss.item():.6f} | PDE: {loss_pde.item():.6f}")

    return model


if __name__ == "__main__":
    train_burgers_pinn()
