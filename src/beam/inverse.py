"""Inverse problem: learn the hidden stiffness (EI0 and taper) from sparse, noisy sensors.

Unknowns EI0 and taper become trainable parameters, learned together with the network. They start from deliberately
wrong guesses (EI0 = 0.6, taper = 0.2; truth 1.0 and 0.5). EI0 stays positive through a log parametrisation and taper
stays in (0, 0.95) through a sigmoid, so stiffness stays positive along the whole span.
The physical parameters use a learning rate 10x that of the network weights: without this they barely move,
because the problem has a long flat valley along which it is hard to travel.

Run:  python src/beam/inverse.py                               10 deflection sensors, 2% noise
      python src/beam/inverse.py --strain 5                    add 5 strain gauges (second sensor type)
      python src/beam/inverse.py --sensors 20 --noise 5 --seed 3 --quick
Writes results/beam/inverse_<sensors>defl_<strain>strain.json and .png
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import beam_reference, sensor_data, strain_data, stiffness, EI0_TRUE, TAPER_TRUE, L
from pinn import BeamPINN, beam_residuals, grad, predict, to_t, DEV, M_SCALE

OUT = Path(__file__).resolve().parents[2] / "results" / "beam"
OUT.mkdir(parents=True, exist_ok=True)

p = argparse.ArgumentParser()
p.add_argument("--sensors", type=int, default=10); p.add_argument("--strain", type=int, default=0)
p.add_argument("--noise", type=float, default=2.0); p.add_argument("--seed", type=int, default=0)
p.add_argument("--iters", type=int, default=4000); p.add_argument("--quick", action="store_true")
a = p.parse_args()
iters = 300 if a.quick else a.iters

torch.manual_seed(a.seed); np.random.seed(a.seed)
ref = beam_reference()
xs, ws = sensor_data(a.sensors, a.noise, a.seed, ref)
xk, kk = strain_data(a.strain, a.noise, a.seed, ref) if a.strain > 0 else (np.zeros(0), np.zeros(0))


class Stiffness(nn.Module):
    def __init__(self, ei0=0.6, taper=0.2):
        super().__init__()
        self.log_ei0 = nn.Parameter(torch.tensor(math.log(ei0)))
        t = taper / 0.95
        self.logit_t = nn.Parameter(torch.tensor(math.log(t / (1 - t))))
    def ei0(self): return torch.exp(self.log_ei0)
    def taper(self): return 0.95 * torch.sigmoid(self.logit_t)
    def ei(self, x): return self.ei0() * (1 - self.taper() * x / L)


model, theta = BeamPINN().to(DEV), Stiffness().to(DEV)
x_f = torch.linspace(0, L, 400, device=DEV).reshape(-1, 1)
x_s, w_s = to_t(xs), to_t(ws)
if a.strain > 0:
    x_k, k_k, k_scale = to_t(xk), to_t(kk), float(np.abs(kk).max())

def loss_fn():
    r1, r2 = beam_residuals(model, x_f, theta.ei)
    parts = {"moment_eq": (r1 ** 2).mean(), "curv_eq": (r2 ** 2).mean(),
             "deflection_data": (((model(x_s)[0] - w_s) / model.ws) ** 2).mean()}
    if a.strain > 0:
        xk_ = x_k.clone().requires_grad_(True)
        curv = grad(grad(model(xk_)[0], xk_), xk_)                 # w'' at the strain gauges
        parts["strain_data"] = (((curv - k_k) / k_scale) ** 2).mean()
    return sum(parts.values()), parts

opt = torch.optim.Adam([{"params": model.parameters(), "lr": 3e-3}, {"params": theta.parameters(), "lr": 3e-2}])
sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.02 ** (1 / iters))
t0 = time.time(); hist = []
for it in range(iters):
    opt.zero_grad(); total, parts = loss_fn(); total.backward(); opt.step(); sched.step()
    if it % 50 == 0: hist.append({"step": it, **{k: float(v.detach()) for k, v in parts.items()}})
    if it % 1000 == 0: print(f"[{it:5d}] loss = {float(total.detach()):.3e}  EI0 = {theta.ei0().item():.3f}  taper = {theta.taper().item():.3f}")
ei0, tp = theta.ei0().item(), theta.taper().item()
w_pred, _ = predict(model, ref["x"]); ei_pred = stiffness(ref["x"], ei0, tp)
rel = lambda u, v: float(np.linalg.norm(u - v) / np.linalg.norm(v))
res = {"deflection_sensors": a.sensors, "strain_gauges": a.strain, "noise_pct": a.noise, "seed": a.seed, "iterations": iters,
       "EI0_identified": ei0, "taper_identified": tp, "EI0_error_pct": 100 * abs(ei0 - EI0_TRUE) / EI0_TRUE,
       "taper_error_pct": 100 * abs(tp - TAPER_TRUE) / TAPER_TRUE, "stiffness_profile_relL2": rel(ei_pred, ref["EI"]),
       "deflection_field_relL2": rel(w_pred, ref["w"]), "train_seconds": round(time.time() - t0), "quick_mode": a.quick}
print(json.dumps(res, indent=1))
tag = f"{a.sensors}defl_{a.strain}strain"
(OUT / f"inverse_{tag}.json").write_text(json.dumps(res, indent=1))

fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
ax[0].plot(ref["x"], ref["w"], label="truth"); ax[0].plot(ref["x"], w_pred, "--", label="PINN"); ax[0].scatter(xs, ws, c="r", s=20, label="noisy sensors", zorder=3)
ax[0].set(title="deflection reconstructed from sensors", xlabel="x / L"); ax[0].legend()
ax[1].plot(ref["x"], ref["EI"], label="true EI(x)"); ax[1].plot(ref["x"], ei_pred, "--", label="identified EI(x)"); ax[1].plot(ref["x"], stiffness(ref["x"], 0.6, 0.2), ":", c="gray", label="initial guess")
ax[1].set(title=f"stiffness identification (profile error {res['stiffness_profile_relL2']:.2f})", xlabel="x / L"); ax[1].legend()
steps = [h["step"] for h in hist]
for k in [k for k in hist[0] if k != "step"]: ax[2].semilogy(steps, [h[k] for h in hist], label=k)
ax[2].set(title="loss components", xlabel="iteration"); ax[2].legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / f"inverse_{tag}.png", dpi=150); print("saved", OUT / f"inverse_{tag}.png")
