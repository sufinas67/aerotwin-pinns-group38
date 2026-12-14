"""Wing-spar beam: exact-ish reference solution and simulated sensors.

The spar is a cantilever Euler-Bernoulli beam (nondimensional units):
  clamped at the root x = 0, free at the tip x = L = 1
  stiffness  EI(x) = EI0 * (1 - taper * x / L)        true values EI0 = 1, taper = 0.5
  lift load  q(x)  = q0 * sqrt(1 - (x / L)^2)         elliptic distribution

Governing equation:  (EI(x) w'')'' = q(x)
Because the tip is free, shear V and moment M follow from the load alone:
  V(x) = integral from x to L of q,    M(x) = integral from x to L of V,    w'' = M / EI(x)
and the deflection w follows by integrating twice from the clamped root.
This gives ground truth for checking the PINN and for simulating sensors.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid as cumtrapz, trapezoid

L, Q0, EI0_TRUE, TAPER_TRUE = 1.0, 1.0, 1.0, 0.5


def load(x, q0=Q0):
    return q0 * np.sqrt(np.clip(1.0 - (x / L) ** 2, 0.0, None))


def stiffness(x, ei0=EI0_TRUE, taper=TAPER_TRUE):
    return ei0 * (1.0 - taper * x / L)


def beam_reference(n=2001, ei0=EI0_TRUE, taper=TAPER_TRUE, q0=Q0):
    """Return shear V, moment M, curvature, slope and deflection w on n points."""
    x = np.linspace(0.0, L, n)
    q = load(x, q0)
    V = -cumtrapz(q, x, initial=0.0) + trapezoid(q, x)      # shear  V(x) = int_x^L q
    M = -cumtrapz(V, x, initial=0.0) + trapezoid(V, x)      # moment M(x) = int_x^L V
    kappa = M / stiffness(x, ei0, taper)                    # curvature w'' = M / EI
    theta = cumtrapz(kappa, x, initial=0.0)                 # slope
    w = cumtrapz(theta, x, initial=0.0)                     # deflection
    return dict(x=x, q=q, V=V, M=M, kappa=kappa, theta=theta, w=w, EI=stiffness(x, ei0, taper))


def sensor_data(n_sensors=10, noise_pct=2.0, seed=0, ref=None):
    """Deflection sensors: random positions, Gaussian noise = noise_pct % of the maximum deflection."""
    ref = ref or beam_reference()
    rng = np.random.default_rng(seed)
    xs = np.sort(rng.uniform(0.1, L, n_sensors))
    ws = np.interp(xs, ref["x"], ref["w"])
    return xs, ws + rng.normal(0.0, noise_pct / 100 * np.abs(ref["w"]).max(), n_sensors)


def strain_data(n_gauges, noise_pct=2.0, seed=0, ref=None):
    """Strain gauges measure the curvature w'' = M / EI at random positions (noise as above)."""
    ref = ref or beam_reference()
    rng = np.random.default_rng(seed + 1000)
    xk = np.sort(rng.uniform(0.05, 0.9, n_gauges))
    return xk, np.interp(xk, ref["x"], ref["kappa"]) + rng.normal(0.0, noise_pct / 100 * ref["kappa"].max(), n_gauges)


if __name__ == "__main__":
    ref = beam_reference()
    print(f"root moment M(0) = {ref['M'][0]:.5f}   (exact value 1/3)")
    print(f"tip deflection w(L) = {ref['w'][-1]:.5f}")
    xs, ws = sensor_data(10, 2.0, seed=0)
    print("10 noisy deflection sensors at x =", np.round(xs, 2))
