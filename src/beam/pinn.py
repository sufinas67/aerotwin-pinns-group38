"""PINN for the wing-spar beam: network, physics residuals and a two-stage trainer.

The fourth-order beam equation (EI w'')'' = q is split into two second-order equations:
    moment equation     M'' = q
    curvature equation  EI(x) w'' = M
One network with two outputs gives the deflection w and the bending moment M.
The boundary conditions are built into the outputs (hard constraints):
    w = x^2 * net    ->  w(0) = 0 and w'(0) = 0      (clamped root)
    M = (L-x)^2 * net ->  M(L) = 0 and M'(L) = 0     (free tip)
so the loss only contains the physics (and sensor data in the inverse problem).
"""
import time
import numpy as np
import torch
import torch.nn as nn

L, Q0 = 1.0, 1.0
W_SCALE, M_SCALE = 0.1, Q0 * L ** 2 / 3          # order-of-magnitude scales that keep the network outputs near 1
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def grad(y, x):
    """dy/dx by automatic differentiation, keeping the graph so we can differentiate again."""
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


class BeamPINN(nn.Module):
    def __init__(self, width=32, depth=4, w_scale=W_SCALE, m_scale=M_SCALE):
        super().__init__()
        layers, d = [], 1
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]; d = width
        layers.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight); nn.init.zeros_(m.bias)
        self.ws, self.ms = w_scale, m_scale

    def forward(self, x):
        o = self.net(x)
        w = self.ws * x ** 2 * o[:, :1]                  # clamped root built in
        M = self.ms * (L - x) ** 2 * o[:, 1:]            # free tip built in
        return w, M


def q_load(x):
    return Q0 * torch.sqrt(torch.clamp(1 - (x / L) ** 2, min=0.0))


def beam_residuals(model, x, ei_fn):
    """Physics residuals at points x (both should be zero for the true solution)."""
    x = x.clone().requires_grad_(True)
    w, M = model(x)
    w_xx = grad(grad(w, x), x)
    M_xx = grad(grad(M, x), x)
    r_moment = (M_xx - q_load(x)) / Q0                   # M'' = q
    r_curv = (ei_fn(x) * w_xx - M) / model.ms            # EI w'' = M
    return r_moment, r_curv


def train(loss_fn, params, adam_iters=5000, lbfgs_iters=1000, lr=1e-3, decay=0.9995, log_every=1000):
    """Adam (global search) followed by L-BFGS (precise refinement). loss_fn returns (total, dict of parts)."""
    params = list(params); hist = []; t0 = time.time()
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=decay)
    for it in range(adam_iters):
        opt.zero_grad(); total, parts = loss_fn(); total.backward(); opt.step(); sched.step()
        if it % 50 == 0:
            hist.append({"step": it, "total": float(total.detach()), **{k: float(v.detach()) for k, v in parts.items()}})
        if it % log_every == 0:
            print(f"[Adam {it:5d}] loss = {float(total.detach()):.3e}")
    if lbfgs_iters > 0:
        opt2 = torch.optim.LBFGS(params, lr=1.0, max_iter=lbfgs_iters, max_eval=int(1.25 * lbfgs_iters), history_size=50,
                                 tolerance_grad=1e-10, tolerance_change=1e-14, line_search_fn="strong_wolfe")
        def closure():
            opt2.zero_grad(); l, _ = loss_fn(); l.backward(); return l
        opt2.step(closure)
    total, parts = loss_fn()
    hist.append({"step": adam_iters + lbfgs_iters, "total": float(total.detach()), **{k: float(v.detach()) for k, v in parts.items()}})
    secs = time.time() - t0
    print(f"[done] final loss = {float(total.detach()):.3e}  ({secs:.0f} s)")
    return hist, secs


def to_t(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV).reshape(-1, 1)


@torch.no_grad()
def predict(model, x):
    w, M = model(to_t(x))
    return w.cpu().numpy().ravel(), M.cpu().numpy().ravel()
