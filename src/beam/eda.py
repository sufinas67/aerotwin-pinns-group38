"""Exploratory analysis of the beam reference data and the simulated sensors.

Run from anywhere:  python src/beam/eda.py
Writes results/beam/eda_beam.png and results/beam/eda_stats.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import beam_reference, sensor_data, L

OUT = Path(__file__).resolve().parents[2] / "results" / "beam"
OUT.mkdir(parents=True, exist_ok=True)

ref = beam_reference()
stats = pd.DataFrame({k: {"min": ref[k].min(), "max": ref[k].max(), "mean": ref[k].mean()} for k in ["q", "V", "M", "EI", "w"]}).T
print(stats.round(4))
stats.to_csv(OUT / "eda_stats.csv")
print(f"\nshare of the root moment already gone at mid-span: {100 * (1 - ref['M'][len(ref['x']) // 2] / ref['M'][0]):.0f}%")

fig, ax = plt.subplots(2, 3, figsize=(14, 7))
for a, k, t in zip(ax.ravel()[:5], ["q", "V", "M", "EI", "w"],
                   ["load q(x)", "shear V(x)", "bending moment M(x)", "stiffness EI(x)", "deflection w(x)"]):
    a.plot(ref["x"], ref[k]); a.set(title=t, xlabel="x / L"); a.grid(alpha=.3)
a = ax.ravel()[5]
a.plot(ref["x"], ref["w"], label="truth")
for n, p in [(5, 5.0), (10, 2.0), (20, 1.0)]:
    xs, ws = sensor_data(n, p, seed=1)
    a.scatter(xs, ws, s=14, label=f"{n} sensors, {p}% noise")
a.set(title="simulated deflection sensors", xlabel="x / L"); a.legend(fontsize=7); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "eda_beam.png", dpi=150)
print("saved", OUT / "eda_beam.png")
