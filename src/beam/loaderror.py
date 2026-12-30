"""What if the assumed load is wrong?  (no neural network, runs in about a minute)

The digital twin and the identification both assume a known lift load q(x). In flight the real load differs.
Here the data are generated with the TRUE load q0 * (1 + delta) while the fit still assumes q0 = 1.

Key idea: the deflection is proportional to load divided by stiffness (w ~ q / EI), and so is the strain (M / EI with M ~ q).
So a load error cannot be told apart from a stiffness error: a load that is 10% too high looks like a stiffness that is 10% too low.
Only the ratio EI0 / q0 is identifiable. The SHAPE of the stiffness profile (the taper) is not affected.

Run:  python src/beam/loaderror.py            (50 random draws per setting)
Writes results/beam/loaderror_results.csv and results/beam/loaderror.png
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid as cumtrapz
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import beam_reference, stiffness, EI0_TRUE, TAPER_TRUE, L

OUT = Path(__file__).resolve().parents[2] / "results" / "beam"
OUT.mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser(); p.add_argument("--draws", type=int, default=50); draws = p.parse_args().draws

ref = beam_reference(); x, M = ref["x"], ref["M"]          # M for the ASSUMED load (q0 = 1)
EI_T = ref["EI"]

def w_model(ei0, tp):  return cumtrapz(cumtrapz(M / (ei0 * (1 - tp * x)), x, initial=0), x, initial=0)
def k_model(ei0, tp):  return M / (ei0 * (1 - tp * x))

def fit(delta, n_defl, n_strain, noise_pct, seed):
    """Data come from the true load (1 + delta) times the assumed load; the fit assumes delta = 0."""
    s = 1.0 + delta; rng = np.random.default_rng(seed)
    w_true, k_true = s * w_model(EI0_TRUE, TAPER_TRUE), s * k_model(EI0_TRUE, TAPER_TRUE)
    xw = np.sort(rng.uniform(0.1, L, n_defl)); xk = np.sort(rng.uniform(0.05, 0.9, n_strain))
    ww = np.interp(xw, x, w_true) + rng.normal(0, noise_pct / 100 * w_true.max(), n_defl)
    kk = np.interp(xk, x, k_true) + rng.normal(0, noise_pct / 100 * k_true.max(), n_strain)
    def res(q):
        return np.concatenate([(np.interp(xw, x, w_model(*q)) - ww) / w_true.max(), (np.interp(xk, x, k_model(*q)) - kk) / k_true.max()])
    r = least_squares(res, (0.6, 0.2), bounds=((0.05, 0.0), (10, 0.95)))
    est = stiffness(x, *r.x)
    shape_err = np.linalg.norm(est / est[0] - EI_T / EI_T[0]) / np.linalg.norm(EI_T / EI_T[0])   # profile shape, ignoring scale
    return r.x[0], r.x[1], 100 * abs(r.x[1] - TAPER_TRUE) / TAPER_TRUE, shape_err

rows = []
for nk in [0, 5]:
    for dpct in [-20, -10, -5, 0, 5, 10, 20]:
        e = np.array([fit(dpct / 100, 10, nk, 2.0, s) for s in range(draws)])
        rows.append(dict(strain_gauges=nk, load_error_pct=dpct, median_EI0_identified=np.median(e[:, 0]),
                         median_EI0_times_load_factor=np.median(e[:, 0] * (1 + dpct / 100)),
                         median_taper_err_pct=np.median(e[:, 2]), median_shape_err=np.median(e[:, 3])))
df = pd.DataFrame(rows); print(df.round(3).to_string(index=False)); df.to_csv(OUT / "loaderror_results.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); d = np.linspace(-20, 20, 100)
for nk, g in df.groupby("strain_gauges"): ax[0].plot(g.load_error_pct, g.median_EI0_identified, "o-", label=f"{nk} strain gauges")
ax[0].plot(d, 1 / (1 + d / 100), "k--", label="1 / (1 + load error)"); ax[0].axhline(1, c="gray", lw=.5)
ax[0].set(xlabel="load error (%)", ylabel="identified EI0 (true value 1.0)", title="A load error is absorbed by EI0"); ax[0].legend(); ax[0].grid(alpha=.3)
for nk, g in df.groupby("strain_gauges"): ax[1].plot(g.load_error_pct, g.median_taper_err_pct, "o-", label=f"{nk} strain gauges")
ax[1].set(xlabel="load error (%)", ylabel="taper error (%)", title="The stiffness shape is not affected"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "loaderror.png", dpi=150); print("saved", OUT / "loaderror.png")
