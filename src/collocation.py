"""Generate the demo turbine-blade mesh and collocation points (Week 2).

The blade is a simplified, parametric shape (not a real CAD model).
Run from the repo root:  python src/twin/collocation.py
"""
import json
from pathlib import Path

import numpy as np

SPAN = 3.0                    # blade height (z)
CHORD = 1.0                   # width at the root
TWIST = np.radians(30)        # twist from root to tip
TIME_WINDOW = 10.0            # seconds
OUT = Path(__file__).parent / "frontend" / "public" / "blade.json"


def blade_xyz(u, v, s):
    """u: 0..1 leading->trailing edge, v: 0..1 root->tip, s: -1..1 across thickness."""
    chord = CHORD * (1 - 0.35 * v)
    x = (u - 0.5) * chord
    thickness = 0.12 * chord * np.sin(np.pi * np.sqrt(u))
    camber = 0.10 * chord * 4 * u * (1 - u)
    y = camber + s * thickness
    a = TWIST * v
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), SPAN * v


def surface_mesh(nu=40, nv=60):
    verts, faces = [], []
    for s in (1, -1):
        offset = len(verts)
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv))
        verts += np.column_stack([c.ravel() for c in blade_xyz(u, v, s)]).tolist()
        for r in range(nv - 1):
            for c in range(nu - 1):
                a = offset + r * nu + c
                faces += [[a, a + 1, a + nu], [a + 1, a + nu + 1, a + nu]]
    return np.array(verts), faces


def collocation_points(n=5000, seed=42):
    """Random (x, y, z, t) inside the blade, where the PDE is enforced."""
    rng = np.random.default_rng(seed)
    u, v = rng.random(n), rng.random(n)
    s = rng.uniform(-1, 1, n)
    t = rng.uniform(0, TIME_WINDOW, n)
    return np.column_stack([*blade_xyz(u, v, s), t])


if __name__ == "__main__":
    verts, faces = surface_mesh()
    points = collocation_points()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"vertices": verts.round(4).tolist(), "faces": faces}))
    data_dir = Path("data/processed")
    data_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / "collocation_points.npy", points)
    print(f"mesh: {len(verts)} vertices, {len(faces)} faces -> {OUT}")
    print(f"collocation points: {points.shape} -> {data_dir}")
