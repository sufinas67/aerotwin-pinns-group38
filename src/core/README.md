# Module 1: Core PINN & 1D Burgers' Validation (`src/core/`)

**Maintainer:** Sufia Nasreen (Team Lead, `intern-sufia`)  
**Project:** AeroTwin: PINNs (Group 38)  
**Target Completion:** December 24, 2026

## Overview
This module implements, evaluates, and validates a PyTorch Physics-Informed Neural Network (PINN) for the 1D viscous Burgers' equation against the Cole-Hopf analytical reference solution.

## Files
- `burgers_pinn.py` — Fully connected `BurgersPINN` architecture, autograd PDE residual ($u_t + u u_x - \nu u_{xx} = 0$), collocation point sampling, and training loop.
- `evaluate_burgers.py` — Cole-Hopf series reference solver (Gauss-Hermite quadrature) and error metrics (relative $L_2$, RMSE, max absolute error).
- `visualize_burgers.py` — Spacetime heatmaps, time-slice profiles ($t = 0.25, 0.50, 0.75$), and JSON artifact export.
- `milestone_check.py` — Repository structure and milestone readiness verification.
- `module_interfaces.py` — Shared interface contracts across `core`, `beam`, `twin`, and `flow`.
- `run_benchmarks.py` — Consolidated CLI runner for training, validation, plotting, and summary export.
- `release_checklist.py` — Dec 24 release sign-off report generator.
- `pr_summary.py` — Markdown PR integration table generator.

## Quick Run
```bash
python src/core/run_benchmarks.py --epochs 1000 --output-dir outputs/burgers
python src/core/pr_summary.py
