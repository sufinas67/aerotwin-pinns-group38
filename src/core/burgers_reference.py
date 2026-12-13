"""1D viscous Burgers' equation reference grid and baseline solver."""

import numpy as np


def create_domain(nx: int = 256, nt: int = 100, t_max: float = 1.0):
    """Return spatial grid x in [-1, 1], time grid t in [0, t_max], and initial state."""
    x = np.linspace(-1.0, 1.0, nx)
    t = np.linspace(0.0, t_max, nt)
    u0 = -np.sin(np.pi * x)
    u0[0] = 0.0
    u0[-1] = 0.0
    return x, t, u0


def solve_burgers_fd(nu: float = 0.01 / np.pi, nx: int = 256, nt: int = 200, t_max: float = 1.0):
    """Explicit upwind/central finite-difference reference solver for validation."""
    x, t, u = create_domain(nx=nx, nt=nt, t_max=t_max)
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    history = np.zeros((nt, nx))
    history[0] = u.copy()

    for n in range(nt - 1):
        u_curr = history[n].copy()
        u_next = u_curr.copy()
        conv = np.where(
            u_curr[1:-1] >= 0,
            u_curr[1:-1] * (u_curr[1:-1] - u_curr[:-2]) / dx,
            u_curr[1:-1] * (u_curr[2:] - u_curr[1:-1]) / dx,
        )
        diff = nu * (u_curr[2:] - 2.0 * u_curr[1:-1] + u_curr[:-2]) / (dx ** 2)
        u_next[1:-1] = u_curr[1:-1] + dt * (-conv + diff)
        u_next[0] = 0.0
        u_next[-1] = 0.0
        history[n + 1] = u_next

    return x, t, history


if __name__ == "__main__":
    x_grid, t_grid, sol = solve_burgers_fd()
    print(f"Grid shape: {sol.shape}, Final max |u|: {np.max(np.abs(sol[-1])):.4f}")
