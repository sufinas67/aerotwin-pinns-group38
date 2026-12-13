# "AeroTwin": Physics-Informed Neural Networks (PINNs)

- **Assignment No.:** ITS/DSML/1800
- **Team:** Team Group No 38 (Lead: Sufia Nasreen)
- **Domain:** Data Science and Machine Learning
- **Project Window:** 05/12/2026 to 05/01/2027
- ## Modular Work Split (1 Module per Member)
- **Module 1 — Core PINN + Burgers Validation (`src/core/`):** Sufia Nasreen (TL) — 1D viscous Burgers' reference solver, PINN training code, and error evaluation vs. exact/reference solution.
- **Module 2 — Wing-Spar Beam (`src/beam/`):** Forward solve, stiffness identification, and analysis of why stiffness identification is challenging.
- **Module 3 — Digital Twin (`src/twin/`):** PINN vs. plain neural network comparison, streaming health tracking, alarm rule, and loss-weighting study.
- **Module 4 — Fluid Flow (`src/flow/`):** Navier-Stokes benchmark + cylinder-wake dataset workflow (download helper, EDA, and pressure reconstruction).

## Repository Structure
- `src/core/` — Core PINN & Burgers validation scripts
- `src/beam/` — Wing-spar beam solver & stiffness identification
- `src/twin/` — Digital twin health tracking & studies
- `src/flow/` — Fluid flow & wake analysis scripts
- `data/` — Local datasets (large `.mat` files kept out of git via `.gitignore`)
- `results/` — Experiment outputs, metrics, and plots
- `docs/` — Documentation and reports

## Team Workflow & Rules
- Each member owns their assigned module folder and commits only to their own branch (`intern-<name>`).
- Target: at least **1 meaningful commit (50+ changed characters)** per active day across **10 different days** before **24 Dec**.
- Shared files (`README.md`, final report) are maintained by the Team Lead (`intern-sufia`) to prevent merge conflicts.
- Pull requests to `main` on **17 Dec** and **24 Dec** for integrated project milestones.
