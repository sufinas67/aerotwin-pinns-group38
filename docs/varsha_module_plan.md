# Varsha: module plan (AeroTwin PINNs)

Module: Wing-spar beam (Module 2), confirmed with the team on 12 Dec

Goal: model a wing spar as a cantilever beam with a physics-informed
neural network (PINN), then identify its hidden stiffness from a few
noisy sensors and find out what limits that identification.

Planned work:
- beam reference solution (ground truth) and simulated sensor data
- exploratory analysis of the beam fields and sensor noise
- PINN model and physics loss (moment and curvature equations)
- forward problem: solve the beam with known stiffness
- inverse problem: learn stiffness from noisy deflection sensors
- identifiability check with a classical least-squares fit
- test of adding strain gauges as a second sensor type
- results tables, figures and a short module write-up

Working method: one small, tested piece per day, committed to this branch.
