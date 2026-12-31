"""Checks for the beam reference solution. Run from the repository root:

    python -m pytest tests/test_beam_reference.py       (if pytest is installed)
    python tests/test_beam_reference.py                  (plain Python, no pytest needed)
"""
import sys
from pathlib import Path
import numpy as np
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "beam"))
from reference import beam_reference, sensor_data, strain_data, stiffness, load, L


def test_root_moment_matches_exact_value():
    # M(0) = integral of s * q(s) ds for the elliptic load = 1/3 exactly.
    # The load has a square-root singularity at the tip, so the error is about 3e-6 on 2001 points
    ref = beam_reference()
    assert abs(ref["M"][0] - 1 / 3) < 1e-5


def test_error_shrinks_when_the_grid_is_refined():
    coarse = abs(beam_reference(2001)["M"][0] - 1 / 3); fine = abs(beam_reference(8001)["M"][0] - 1 / 3)
    assert fine < coarse / 4


def test_tip_deflection_matches_independent_quadrature():
    ref = beam_reference()
    M = lambda x: quad(lambda s: load(s) * (s - x), x, L)[0]
    w_tip = quad(lambda x: (L - x) * M(x) / stiffness(x), 0, L)[0]
    assert abs(ref["w"][-1] - w_tip) / w_tip < 1e-3


def test_boundary_conditions():
    ref = beam_reference()
    assert ref["w"][0] == 0 and ref["theta"][0] == 0          # clamped root
    assert abs(ref["M"][-1]) < 1e-12 and abs(ref["V"][-1]) < 1e-12   # free tip: no moment, no shear


def test_deflection_scales_inversely_with_stiffness():
    w1 = beam_reference(ei0=1.0)["w"][-1]; w2 = beam_reference(ei0=2.0)["w"][-1]
    assert abs(w1 / w2 - 2.0) < 1e-9


def test_sensors_are_reproducible_and_noise_has_the_right_size():
    xs1, ws1 = sensor_data(10, 2.0, seed=3); xs2, ws2 = sensor_data(10, 2.0, seed=3)
    assert np.array_equal(ws1, ws2) and len(xs1) == 10
    ref = beam_reference(); big = sensor_data(20000, 2.0, seed=0, ref=ref)
    resid = big[1] - np.interp(big[0], ref["x"], ref["w"])
    assert abs(resid.std() / np.abs(ref["w"]).max() - 0.02) < 0.002   # 2% of the maximum deflection


def test_strain_gauges_read_curvature():
    ref = beam_reference(); xk, kk = strain_data(2000, 0.0, seed=0, ref=ref)
    assert np.allclose(kk, np.interp(xk, ref["x"], ref["M"] / ref["EI"]), atol=1e-12)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("passed:", t.__name__)
    print(f"all {len(tests)} checks passed")
