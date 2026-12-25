"""Dataset loader and verification utilities for cylinder_nektar_wake.mat."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import torch


@dataclass(frozen=True)
class CylinderWakeDataset:
    """Flattened spatio-temporal 2D cylinder wake dataset."""

    x: np.ndarray       # (N * T, 1) float32
    y: np.ndarray       # (N * T, 1) float32
    t: np.ndarray       # (N * T, 1) float32
    u: np.ndarray       # (N * T, 1) float32
    v: np.ndarray       # (N * T, 1) float32
    p: np.ndarray       # (N * T, 1) float32
    n_spatial: int
    n_time: int

    @property
    def total_points(self) -> int:
        return int(self.x.shape[0])

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lower_bounds, upper_bounds) for (x, y, t)."""
        lb = np.array(
            [self.x.min(), self.y.min(), self.t.min()], dtype=np.float32
        )
        ub = np.array(
            [self.x.max(), self.y.max(), self.t.max()], dtype=np.float32
        )
        return lb, ub


def _validate_mat_structure(mat: dict[str, Any]) -> None:
    required_keys = {"X_star", "t", "U_star", "p_star"}
    missing = required_keys - set(mat.keys())
    if missing:
        raise KeyError(
            f"Missing required keys in .mat file: {sorted(missing)}. "
            f"Found keys: {sorted(k for k in mat.keys() if not k.startswith('__'))}"
        )

    x_star = mat["X_star"]
    t_arr = mat["t"]
    u_star = mat["U_star"]
    p_star = mat["p_star"]

    if x_star.ndim != 2 or x_star.shape[1] != 2:
        raise ValueError(f"Expected X_star shape (N, 2), got {x_star.shape}")
    n_spatial = x_star.shape[0]

    if t_arr.ndim != 2 or t_arr.shape[1] != 1:
        raise ValueError(f"Expected t shape (T, 1), got {t_arr.shape}")
    n_time = t_arr.shape[0]

    if u_star.shape != (n_spatial, 2, n_time):
        raise ValueError(
            f"Expected U_star shape ({n_spatial}, 2, {n_time}), got {u_star.shape}"
        )
    if p_star.shape != (n_spatial, n_time):
        raise ValueError(
            f"Expected p_star shape ({n_spatial}, {n_time}), got {p_star.shape}"
        )


def load_cylinder_wake_mat(mat_path: str | Path) -> CylinderWakeDataset:
    """Load and validate cylinder_nektar_wake.mat into flattened float32 arrays."""
    path = Path(mat_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place 'cylinder_nektar_wake.mat' "
            "there before running data-dependent workflows."
        )

    mat = scipy.io.loadmat(str(path))
    _validate_mat_structure(mat)

    x_star = np.asarray(mat["X_star"], dtype=np.float32)  # (N, 2)
    t_star = np.asarray(mat["t"], dtype=np.float32)       # (T, 1)
    u_star = np.asarray(mat["U_star"], dtype=np.float32)  # (N, 2, T)
    p_star = np.asarray(mat["p_star"], dtype=np.float32)  # (N, T)

    n_spatial = x_star.shape[0]
    n_time = t_star.shape[0]

    # Tile spatial coordinates across T snapshots and time across N spatial points
    xx = np.tile(x_star[:, 0:1], (1, n_time))   # (N, T)
    yy = np.tile(x_star[:, 1:2], (1, n_time))   # (N, T)
    tt = np.tile(t_star.T, (n_spatial, 1))      # (N, T)

    uu = u_star[:, 0, :]                        # (N, T)
    vv = u_star[:, 1, :]                        # (N, T)
    pp = p_star                                 # (N, T)

    arrays = {
        "x": xx.reshape(-1, 1),
        "y": yy.reshape(-1, 1),
        "t": tt.reshape(-1, 1),
        "u": uu.reshape(-1, 1),
        "v": vv.reshape(-1, 1),
        "p": pp.reshape(-1, 1),
    }

    for name, arr in arrays.items():
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Dataset field '{name}' contains NaN or Inf values.")

    return CylinderWakeDataset(
        x=arrays["x"],
        y=arrays["y"],
        t=arrays["t"],
        u=arrays["u"],
        v=arrays["v"],
        p=arrays["p"],
        n_spatial=n_spatial,
        n_time=n_time,
    )


def inspect_dataset(dataset: CylinderWakeDataset) -> dict[str, Any]:
    """Compute shape and summary statistics for dataset verification."""
    fields = {
        "x": dataset.x,
        "y": dataset.y,
        "t": dataset.t,
        "u": dataset.u,
        "v": dataset.v,
        "p": dataset.p,
    }
    stats = {
        name: {
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "std": float(arr.std()),
        }
        for name, arr in fields.items()
    }
    return {
        "n_spatial": dataset.n_spatial,
        "n_time": dataset.n_time,
        "total_points": dataset.total_points,
        "stats": stats,
    }


def to_device_tensors(
    *arrays: np.ndarray, device: torch.device, requires_grad: bool = False
) -> tuple[torch.Tensor, ...]:
    """Convert NumPy arrays to float32 PyTorch tensors on the target device."""
    return tuple(
        torch.tensor(arr, dtype=torch.float32, device=device, requires_grad=requires_grad)
        for arr in arrays
    )
