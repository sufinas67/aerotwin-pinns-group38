# Wing-spar beam module (Module 2)

Part of the AeroTwin project: a physics-informed neural network (PINN) model of a wing spar.

## What this module does
1. Builds a reference solution of a cantilever beam (the wing spar) and simulates noisy sensors.
2. Explores the data (loads, moment, stiffness, deflection, sensor noise).
3. Trains a PINN that solves the beam equation with **known** stiffness (forward problem).
4. Trains a PINN that **learns the hidden stiffness** from a few noisy sensors (inverse problem).
5. Explains with a classical, non-neural benchmark why this inverse problem is hard, and tests whether strain gauges fix it.

## The physics in plain words
The spar is clamped at the root (x = 0) and free at the tip (x = 1). Its stiffness EI(x) = EI0 (1 - taper x) decreases towards the tip,
and the lift load is elliptic. The beam equation (EI w'')'' = q is split into two second-order equations that are easier to train:
- moment equation: M'' = q
- curvature equation: EI(x) w'' = M

Here w is the deflection and M the bending moment. The boundary conditions are built into the network output (w = x^2 * net, M = (1-x)^2 * net),
so the loss contains only physics and sensor data. Because the beam is statically determinate, M depends only on the load, never on stiffness.
Stiffness enters only through EI w'' = M, which is why it has to be learned from deflection or strain readings.

## Files
| File | Purpose |
|---|---|
| reference.py | beam reference solution and sensor simulation (ground truth) |
| eda.py | exploratory analysis and figure |
| pinn.py | network, physics residuals and trainer |
| forward.py | forward problem: known stiffness |
| inverse.py | inverse problem: learn stiffness from sensors (option: add strain gauges) |
| identifiability.py | classical benchmark and the strain-gauge test (no neural network) |

## How to run
Needs Python 3.10 or later with numpy, scipy, pandas, matplotlib and torch. Run from the repository root:
```
python src/beam/reference.py
python src/beam/eda.py
python src/beam/forward.py          # add --quick for a short smoke test
python src/beam/inverse.py          # add --strain 5 for strain gauges
python src/beam/identifiability.py
```
Outputs go to `results/beam/`.

## Key results
See `docs/beam_module_notes.md`.
