"""Forward problem: stiffness is KNOWN, no sensor data. The PINN must find w(x) and M(x) from the equations alone.

Run:  python src/beam/forward.py          (full run, a few minutes on CPU)
      python src/beam/forward.py --quick  (short smoke test)
Writes results/beam/forward_results.json and results/beam/beam_forward.png
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import beam_reference, EI0_TRUE, TAPER_TRUE, L
from pinn import BeamPINN, beam_residuals, train, predict, DEV

OUT = Path(__file__).resolve().parents[2] / "results" / "beam"
OUT.mkdir(parents=True, exist_ok=True)

p = argparse.ArgumentParser(); p.add_argument("--quick", action="store_true"); a = p.parse_args()
adam, lbfgs = (300, 50) if a.quick else (5000, 1000)

torch.manual_seed(0); np.random.seed(0)
ref = beam_reference()
model = BeamPINN().to(DEV)
x_f = torch.linspace(0, L, 400, device=DEV).reshape(-1, 1)
ei_known = lambda x: EI0_TRUE * (1 - TAPER_TRUE * x / L)

def loss_fn():
    r1, r2 = beam_residuals(model, x_f, ei_known)
    l1, l2 = (r1 ** 2).mean(), (r2 ** 2).mean()
    return l1 + l2, {"moment_eq": l1, "curv_eq": l2}

hist, secs = train(loss_fn, model.parameters(), adam_iters=adam, lbfgs_iters=lbfgs)
w_p, M_p = predict(model, ref["x"])
rel = lambda a_, b_: float(np.linalg.norm(a_ - b_) / np.linalg.norm(b_))
res = {"rel_L2_deflection": rel(w_p, ref["w"]), "rel_L2_moment": rel(M_p, ref["M"]),
       "tip_deflection_error": float(abs(w_p[-1] - ref["w"][-1]) / abs(ref["w"][-1])), "train_seconds": round(secs), "quick_mode": a.quick}
print(json.dumps(res, indent=1))
(OUT / "forward_results.json").write_text(json.dumps(res, indent=1))

fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
ax[0].plot(ref["x"], ref["w"], label="numerical"); ax[0].plot(ref["x"], w_p, "--", label="PINN"); ax[0].set(title=f"deflection (relL2 {res['rel_L2_deflection']:.1e})", xlabel="x / L"); ax[0].legend()
ax[1].plot(ref["x"], ref["M"], label="numerical"); ax[1].plot(ref["x"], M_p, "--", label="PINN"); ax[1].set(title=f"moment (relL2 {res['rel_L2_moment']:.1e})", xlabel="x / L"); ax[1].legend()
ax[2].semilogy(ref["x"], np.abs(w_p - ref["w"]) + 1e-12, label="|w error|"); ax[2].semilogy(ref["x"], np.abs(M_p - ref["M"]) + 1e-12, label="|M error|"); ax[2].set(title="pointwise error", xlabel="x / L"); ax[2].legend()
steps = [h["step"] for h in hist]
for k in ("moment_eq", "curv_eq"): ax[3].semilogy(steps, [h[k] for h in hist], label=k)
ax[3].set(title="physics loss", xlabel="iteration"); ax[3].legend()
plt.tight_layout(); plt.savefig(OUT / "beam_forward.png", dpi=150); print("saved", OUT / "beam_forward.png")
