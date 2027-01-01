"""Train a bounded-output AeroTwin demonstration PINN.

Run from repository root:
    python src/twin/backend/train_pinn.py

Back up artifacts before running; this script overwrites the checkpoint and history.
"""
from pathlib import Path
import json
import sys
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from pinn_model import (
    HeatPINN, heat_equation_residual, DEVICE, ALPHA,
    AMBIENT_C, ROOT_C, TIME_MAX
)

ARTIFACTS = HERE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)
CHECKPOINT = ARTIFACTS / "pinn_heat_model.pt"
HISTORY = ARTIFACTS / "training_history.json"

torch.manual_seed(42)
np.random.seed(42)


def make_training_points(n_interior=1600, n_initial=500, n_root=500, n_surface=700):
    collocation_file = ROOT / "data" / "processed" / "collocation_points.npy"
    if not collocation_file.exists():
        raise FileNotFoundError("Run python src/collocation.py first.")
    all_points = np.load(collocation_file).astype(np.float32)
    interior = all_points[np.random.choice(len(all_points), min(n_interior, len(all_points)), replace=False)]

    # Initial temperature = ambient at t=0.
    initial = interior[np.random.choice(len(interior), n_initial, replace=True)].copy()
    initial[:, 3] = 0.0
    initial_y = np.zeros((len(initial), 1), dtype=np.float32)

    mesh_file = ROOT / "src/twin/frontend/public/blade.json"
    if not mesh_file.exists():
        raise FileNotFoundError("Run python src/collocation.py first to generate blade.json.")
    vertices = np.asarray(json.loads(mesh_file.read_text(encoding="utf-8"))["vertices"], dtype=np.float32)

    root_mask = np.isclose(vertices[:, 2], 0.0, atol=1e-5)
    root_vertices = vertices[root_mask]
    surface_vertices = vertices[~root_mask]
    if len(root_vertices) == 0 or len(surface_vertices) == 0:
        raise RuntimeError("Could not identify both root and non-root blade vertices.")

    root_xyz = root_vertices[np.random.choice(len(root_vertices), n_root, replace=True)]
    root_t = np.random.uniform(0.05, TIME_MAX, (n_root, 1)).astype(np.float32)
    root = np.column_stack([root_xyz, root_t]).astype(np.float32)
    root_y = np.ones((n_root, 1), dtype=np.float32)

    surface_xyz = surface_vertices[np.random.choice(len(surface_vertices), n_surface, replace=True)]
    surface_t = np.random.uniform(0.05, TIME_MAX, (n_surface, 1)).astype(np.float32)
    surface = np.column_stack([surface_xyz, surface_t]).astype(np.float32)
    surface_y = np.zeros((n_surface, 1), dtype=np.float32)

    boundary = np.vstack([root, surface]).astype(np.float32)
    boundary_y = np.vstack([root_y, surface_y]).astype(np.float32)
    return interior, initial, initial_y, boundary, boundary_y


def main():
    interior_np, initial_np, initial_y_np, boundary_np, boundary_y_np = make_training_points()
    interior = torch.tensor(interior_np, dtype=torch.float32, device=DEVICE)
    initial = torch.tensor(initial_np, dtype=torch.float32, device=DEVICE)
    initial_y = torch.tensor(initial_y_np, dtype=torch.float32, device=DEVICE)
    boundary = torch.tensor(boundary_np, dtype=torch.float32, device=DEVICE)
    boundary_y = torch.tensor(boundary_y_np, dtype=torch.float32, device=DEVICE)

    model = HeatPINN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    mse = nn.MSELoss()
    history = []
    epochs = 2500

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        ids = torch.randint(0, len(interior), (256,), device=DEVICE)
        residual = heat_equation_residual(model, interior[ids], ALPHA)
        physics_loss = residual.square().mean()
        initial_loss = mse(model.forward_theta(initial), initial_y)
        boundary_loss = mse(model.forward_theta(boundary), boundary_y)
        total_loss = physics_loss + 20.0 * initial_loss + 30.0 * boundary_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if epoch == 1 or epoch % 100 == 0:
            row = {
                "epoch": epoch,
                "total_loss": float(total_loss.detach().cpu()),
                "physics_loss": float(physics_loss.detach().cpu()),
                "initial_loss": float(initial_loss.detach().cpu()),
                "boundary_loss": float(boundary_loss.detach().cpu()),
            }
            history.append(row)
            print(
                f"epoch {epoch:4d}/{epochs} total={row['total_loss']:.6e} "
                f"physics={row['physics_loss']:.6e} "
                f"initial={row['initial_loss']:.6e} boundary={row['boundary_loss']:.6e}"
            )

    # Validate full blade at t=8.3 s and separately assess the sampled BCs.
    model.eval()
    mesh = np.asarray(json.loads((ROOT / "src/twin/frontend/public/blade.json").read_text())["vertices"], dtype=np.float32)
    full_points = np.column_stack([mesh, np.full(len(mesh), 8.3, dtype=np.float32)])
    with torch.no_grad():
        pred = model(torch.tensor(full_points, dtype=torch.float32, device=DEVICE)).squeeze(1).cpu().numpy()
        init_pred = model(initial).squeeze(1).cpu().numpy()
        boundary_pred = model(boundary).squeeze(1).cpu().numpy()
        n_root = 500

    root_pred = boundary_pred[:n_root]
    surface_pred = boundary_pred[n_root:]

    validation = {
        "mesh_vertices": int(len(pred)),
        "mesh_time_s": 8.3,
        "mesh_min_c": float(pred.min()),
        "mesh_max_c": float(pred.max()),
        "mesh_mean_c": float(pred.mean()),
        "mesh_below_ambient_count": int(
            np.sum(pred < AMBIENT_C - 1e-3)
        ),
        "mesh_above_root_count": int(
            np.sum(pred > ROOT_C + 1e-3)
        ),
        "initial_mae_c": float(
            np.mean(np.abs(init_pred - AMBIENT_C))
        ),
        "root_boundary_mae_c": float(
            np.mean(np.abs(root_pred - ROOT_C))
        ),
        "surface_boundary_mae_c": float(
            np.mean(np.abs(surface_pred - AMBIENT_C))
        ),
        "warning": (
            "Bounded output enforces [300,800] C only; "
            "it does not prove physical accuracy."
        ),
    }
    surface_pred = boundary_pred[500:]
    validation = {
        "mesh_vertices": int(len(pred)),
        "mesh_time_s": 8.3,
        "mesh_min_c": float(pred.min()),
        "mesh_max_c": float(pred.max()),
        "mesh_mean_c": float(pred.mean()),
        "mesh_below_ambient_count": int(np.sum(pred < AMBIENT_C - 1e-3)),
        "mesh_above_root_count": int(np.sum(pred > ROOT_C + 1e-3)),
        "initial_mae_fraction": float(np.mean(np.abs(init_pred))),
        "root_boundary_mae_fraction": float(np.mean(np.abs(root_pred - 1.0))),
        "surface_boundary_mae_fraction": float(np.mean(np.abs(surface_pred))),
        "warning": "Bounded output enforces [300,800] C only; it does not prove physical accuracy.",
    }
    print("\nFull-mesh validation at 8.3 s:")
    for key, value in validation.items():
        print(f"{key}: {value}")

    model.cpu()
    payload = {
        "model_state": model.state_dict(),
        "epochs": epochs,
        "device": str(DEVICE),
        "alpha": ALPHA,
        "ambient_c": AMBIENT_C,
        "root_c": ROOT_C,
        "loss_history": history,
        "validation": validation,
        "assumptions": (
            "Synthetic initial condition 300 C; synthetic blade-root boundary 800 C; "
            "other blade surfaces 300 C; alpha=0.01 assumed. Not validated engineering data."
        ),
    }
    torch.save(payload, CHECKPOINT)
    HISTORY.write_text(json.dumps({
        "device": str(DEVICE), "epochs": epochs, "alpha_assumed": ALPHA,
        "initial_temperature_c": AMBIENT_C, "root_boundary_temperature_c": ROOT_C,
        "loss_history": history, "validation": validation,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved model: {CHECKPOINT}")
    print(f"Saved history: {HISTORY}")
    print("Training complete. Review boundary errors and physics residual before claiming validation.")


if __name__ == "__main__":
    main()
