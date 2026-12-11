# Varsha: module plan (AeroTwin PINNs)

Module: Digital twin (proposed, pending team confirmation)

Goal: build a physics-informed twin of a wing spar that reconstructs the
structure from a few noisy sensors, tracks stiffness loss over time, and
raises an alarm when health drops.

Planned work:
- sensor data simulation (noise, sensor positions)
- PINN model and physics loss
- comparison against a plain data-only neural network
- streaming update of the twin and alarm rule
- loss-weighting study and robustness test
- results tables, figures and a short module write-up

Working method: one small, tested piece per day, committed to this branch.
