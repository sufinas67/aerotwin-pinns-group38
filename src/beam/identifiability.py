"""Why is stiffness hard to identify from deflection sensors alone?  (no neural network, runs in seconds)

We fit the SAME two unknowns (EI0, taper) with classical non-linear least squares and the exact physics.
This is the best that any method can do with these sensors, so it separates "the network is weak" from
"the sensors do not contain enough information".

Prints three diagnostics, then a Monte-Carlo table of the identification error:
  (a) conditioning: correlation between EI0 and taper in the deflection data
  (b) which part of the span the tip deflection comes from
  (c) median stiffness-profile error against the number of strain gauges (0, 3, 5, 10) at 1, 2, 5 % noise

Run:  python src/beam/identifiability.py            (100 random draws per setting)
      python src/beam/identifiability.py --draws 30  (faster)
Writes results/beam/classical_floor.csv and results/beam/identifiability_floor.png
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid as cumtrapz, trapezoid
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import beam_reference, stiffness, EI0_TRUE, TAPER_TRUE, L

OUT = Path(__file__).resolve().parents[2] / "results" / "beam"
OUT.mkdir(parents=True, exist_ok=True)
p = argparse.ArgumentParser(); p.add_argument("--draws", type=int, default=100); draws = p.parse_args().draws

ref = beam_reference(); x, M = ref["x"], ref["M"]
W_T, K_T, EI_T = ref["w"], ref["kappa"], ref["EI"]

def w_model(ei0, tp):                                  # deflection for a given stiffness (the moment does not depend on it)
    return cumtrapz(cumtrapz(M / (ei0 * (1 - tp * x)), x, initial=0), x, initial=0)
def k_model(ei0, tp):
    return M / (ei0 * (1 - tp * x))

def classical_fit(n_defl, n_strain, noise_pct, seed):
    rng = np.random.default_rng(seed)
    xw = np.sort(rng.uniform(0.1, L, n_defl)); xk = np.sort(rng.uniform(0.05, 0.9, n_strain))
    ww = np.interp(xw, x, W_T) + rng.normal(0, noise_pct / 100 * W_T.max(), n_defl)
    kk = np.interp(xk, x, K_T) + rng.normal(0, noise_pct / 100 * K_T.max(), n_strain)
    def res(q):
        return np.concatenate([(np.interp(xw, x, w_model(*q)) - ww) / W_T.max(), (np.interp(xk, x, k_model(*q)) - kk) / K_T.max()])
    s = least_squares(res, (0.6, 0.2), bounds=((0.05, 0.0), (10, 0.95)))
    est = stiffness(x, *s.x)
    return float(np.linalg.norm(est - EI_T) / np.linalg.norm(EI_T)), 100 * abs(s.x[1] - TAPER_TRUE) / TAPER_TRUE

# (a) conditioning
rng = np.random.default_rng(0); xs0 = np.sort(rng.uniform(0.1, L, 10)); h = 1e-5
f = lambda q: np.interp(xs0, x, w_model(*q))
J = np.column_stack([(f((EI0_TRUE + h, TAPER_TRUE)) - f((EI0_TRUE - h, TAPER_TRUE))) / (2 * h),
                     (f((EI0_TRUE, TAPER_TRUE + h)) - f((EI0_TRUE, TAPER_TRUE - h))) / (2 * h)])
cov = (0.02 * W_T.max()) ** 2 * np.linalg.inv(J.T @ J)
print(f"(a) 10 deflection sensors, 2% noise: uncertainty of taper = {100 * np.sqrt(cov[1, 1]) / TAPER_TRUE:.0f}% of its true value; "
      f"correlation(EI0, taper) = {cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]):.3f}")
# (b) where does the deflection come from?
integrand = (L - x) * K_T
for lo, hi in [(0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)]:
    m = (x >= lo) & (x <= hi)
    print(f"(b) share of tip deflection from x in [{lo:.2f}, {hi:.2f}]: {100 * trapezoid(integrand[m], x[m]) / trapezoid(integrand, x):.1f}%")
# (c) Monte-Carlo table
rows = []
for nk in [0, 3, 5, 10]:
    for noise in [1.0, 2.0, 5.0]:
        e = np.array([classical_fit(10, nk, noise, s) for s in range(draws)])
        rows.append(dict(deflection_sensors=10, strain_gauges=nk, noise_pct=noise, median_profile_err=np.median(e[:, 0]),
                         p25=np.percentile(e[:, 0], 25), p75=np.percentile(e[:, 0], 75), median_taper_err_pct=np.median(e[:, 1])))
df = pd.DataFrame(rows); print("\n(c) classical identification floor (" + str(draws) + " draws per row)\n" + df.round(3).to_string(index=False))
df.to_csv(OUT / "classical_floor.csv", index=False)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
for noise, g in df.groupby("noise_pct"): ax.plot(g.strain_gauges, g.median_profile_err, "o-", label=f"{noise}% noise")
ax.set(xlabel="number of strain gauges (plus 10 deflection sensors)", ylabel="median stiffness-profile error", title="Classical identification floor"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "identifiability_floor.png", dpi=150); print("saved", OUT / "identifiability_floor.png")
