# AeroTwin — Module 4: Fluid Flow (2D Cylinder Wake PINN) Results

**Project:** AeroTwin (`ITS/DSML/1800`, Team Group 38)  
**Module:** Module 4 — Fluid Flow (2D Flow Past a Cylinder)  
**Branch:** `intern-paresh`

---

## 1. Introduction
Module 4 implements a **data-assimilated downstream wake reconstruction** Physics-Informed Neural Network (PINN) for 2D unsteady incompressible flow behind a circular cylinder at Reynolds number $Re = 100$. Rather than solving a complete forward cylinder CFD boundary-value problem from scratch, the model reconstructs the velocity field $(u, v)$ and unsupervised pressure field $p$ (up to an additive constant) in the downstream wake using sparse velocity observations $(u, v)$ combined with the 2D Navier–Stokes governing equations.

---

## 2. PyTorch & CUDA GPU Setup
- **Virtual Environment:** `.venv/` (Python `3.13.15`)
- **Deep Learning Framework:** PyTorch `2.11.0+cu128`
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (6,141 MB VRAM, Driver `621.40`, CUDA `13.5`)
- **Key Libraries:** `numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`, `pandas 3.1.2`, `pyyaml 6.0.4`, `tqdm 4.70.1`, `pytest 9.2.0`

---

## 3. Cylinder Wake Dataset Details
- **File:** `data/raw/cylinder_nektar_wake.mat` (`24,081,984` bytes, Raissi et al., 2019 `PINNs` benchmark)
- **Variables & Shapes:**
  - `X_star`: `(5000, 2)` (`float64`) — spatial coordinates $(x, y)$
  - `t`: `(200, 1)` (`float64`) — time snapshots ($\Delta t = 0.1$)
  - `U_star`: `(5000, 2, 200)` (`float64`) — velocity components $(u, v)$
  - `p_star`: `(5000, 200)` (`float64`) — reference pressure $p$
- **Total Spatio-Temporal Points:** `1,000,000` (`5,000` spatial $\times$ `200` time steps), `0` NaN/Inf values.
- **Domain & Field Ranges (`float32`):**
  - $x \in [1.0, 8.0]$, $y \in [-2.0, 2.0]$, $t \in [0.0, 19.9]$
  - $u \in [-0.2403, 1.3226]$ (mean `0.8602`, std `0.2837`)
  - $v \in [-0.6241, 0.6234]$ (mean `0.0043`, std `0.2741`)
  - $p \in [-0.5365, 0.0725]$ (mean `-0.0822`, std `0.1027`)

---

## 4. PINN Model & Navier–Stokes Implementation
- **Architecture (`src/fluid_flow/model.py`):** `CylinderPINN` MLP with `8` hidden layers $\times$ `32` units, `tanh` activation, Xavier normal initialization, and built-in $[-1, 1]^3$ input normalization.
- **Formulation (`src/fluid_flow/physics.py`):** `streamfunction` mode outputs $(\psi, p)$ and computes $u = \frac{\partial \psi}{\partial y}$ and $v = -\frac{\partial \psi}{\partial x}$ via `torch.autograd.grad`, satisfying continuity ($\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$) identically.
- **Governing PDEs ($Re = 100.0$, $\lambda_1 = 1.0$, $\lambda_2 = \nu = 0.01$):**
  $$r_u = u_t + \lambda_1(u u_x + v u_y) + p_x - \lambda_2(u_{xx} + u_{yy}) = 0$$
  $$r_v = v_t + \lambda_1(u v_x + v v_y) + p_y - \lambda_2(v_{xx} + v_{yy}) = 0$$
- **Loss & Sampling (`src/fluid_flow/losses.py`, `src/fluid_flow/sampler.py`):**
  - `loss_total = loss_data + loss_pde`, where `loss_data = MSE(u) + MSE(v)` (pressure is unsupervised) and `loss_pde = MSE(r_u) + MSE(r_v)`.
  - Configured loss weights: `data = 1.0`, `pde = 1.0`, `boundary = 0.0`, `initial = 0.0`.
  - **Boundary & Initial Conditions:** Cylinder no-slip, inlet/outlet boundary conditions, and $t = 0$ initial conditions are **not** enforced during the reported training runs (`boundary` and `initial` weights are `0.0`).
  - `5,000` uniformly sampled training points and stratified collocation points (`batch_size = 2500` per step).
- **Current Training Pipeline (`src/fluid_flow/train.py`, `src/fluid_flow/config.py`):**
  - **Reproducibility & Warm-Start Resume:** Seeds Python `random`, `numpy`, `torch`, and `torch.cuda`, uses deterministic per-epoch collocation sampling (`seed = cfg.seed + epoch`), and saves/restores RNG states, `optimizer_state_dict` (omitted when L-BFGS runs), `epoch`, `best_train_loss`, `seed`, and `config`.
  - **Checkpointing & CLI:** Saves periodic Adam checkpoints (`checkpoint_interval: 1000` → `pinn_cylinder_epoch_{epoch}.pt`) and `pinn_cylinder_lowest_train_loss.pt` (evaluated on post-update weights). Supports `--resume <checkpoint>` and `--lbfgs-only` (requires `--resume`).
  - **Chunked Full-Dataset L-BFGS:** `compute_chunked_full_batch_loss` accumulates sample-weighted data and PDE losses independently over memory-bounded chunks (`chunk_size = cfg.training.batch_size`) so full-dataset L-BFGS runs within 6 GB VRAM.
  - **Leakage-Free Temporal Split (`src/fluid_flow/sampler.py`, `src/fluid_flow/config.py`):** `DataConfig.reserved_eval_snapshots = (0, 50, 100, 150, 199)` reserves those five snapshots exclusively for evaluation, and `sample_training_points` excludes them from training observation sampling.
  - **Checkpoint-Based Evaluation (`src/fluid_flow/evaluate.py`):** `evaluate_checkpoint` restores `ModelConfig` and `PhysicsConfig` from checkpoint metadata (`ckpt["config"]`, falling back to YAML only for legacy checkpoints without `"config"`) and validates `batch_size > 0` and `0 <= snapshot_index < n_time`.

---

## 5. Adam Training Results (5,000 Epochs)
- **Settings:** `lr = 0.001`, `epochs = 5000`, `batch_size = 2500` (random 2,500-point mini-batches drawn from all 5,000 training observations + resampled 2,500 collocation points per epoch)
- **Runtime & Memory:** `11m 21s` on RTX 4050 GPU; peak GPU memory `276.46 MB`
- **Loss Progression:**
  - Epoch `1`: `total = 0.904838` | `data = 0.893183` | `pde = 0.011655`
  - Epoch `1000`: `total = 0.096359` | `data = 0.095401` | `pde = 0.000959`
  - Epoch `2000`: `total = 0.092157` | `data = 0.090679` | `pde = 0.001478`
  - Epoch `3000`: `total = 0.092818` | `data = 0.091255` | `pde = 0.001563`
  - Epoch `3500`: `total = 0.018069` | `data = 0.013830` | `pde = 0.004239` *(escaped steady-wake plateau)*
  - Epoch `4000`: `total = 0.010621` | `data = 0.007499` | `pde = 0.003121`
  - Epoch `5000`: `total = 0.005811` | `data = 0.004054` | `pde = 0.001757`
- **Temporal Variation (`results/fluid_flow/temporal_probes.png` — Adam 5,000-epoch checkpoint, not L-BFGS):**
  - Near wake `(1.99, -0.04)`: `std_t(u)` `0.0599` vs `0.0904` (true); `std_t(v)` `0.3617` vs `0.4061` (true)
  - Mid wake `(3.47, 0.53)`: `std_t(u)` `0.2236` vs `0.2252` (true); `std_t(v)` `0.3519` vs `0.3682` (true)
  - Far wake `(6.02, -0.04)`: `std_t(u)` `0.0524` vs `0.0571` (true); `std_t(v)` `0.3910` vs `0.4031` (true)

---

## 6. L-BFGS Fine-Tuning Results (Current Leakage-Free Benchmark)
- **Base Checkpoint:** `checkpoints/fluid_flow/pinn_cylinder_lowest_train_loss.pt` (`epoch = 4972`, `best_train_loss = 0.007234`)
- **Settings:** `torch.optim.LBFGS(max_iter=500, history_size=50, line_search_fn="strong_wolfe")` via `compute_chunked_full_batch_loss` over all `5,000` leakage-free training observations and `5,000` fixed collocation points (`chunk_size = 2500`)
- **Runtime & Memory:** `125.51s` (`2m 06s`) on RTX 4050 GPU; peak GPU memory `267.47 MB`; `0` NaNs/Infs
- **Final Chunked Full-Dataset Total Loss:** `0.002324`
- **Adam (5,000 Epochs, Leakage-Free Split) Reference:** `734.01s` (`12m 14s`), peak GPU memory `534.22 MB`, final epoch 5000 mini-batch loss `0.007622` (`data = 0.005248`, `pde = 0.002374`).

*(Earlier fixed-subset experiment `pinn_cylinder_lbfgs.pt` without snapshot exclusion achieved `0.001579` on a fixed 2,500-point subset.)*

---

## 7. Adam vs. L-BFGS Comparison (Leakage-Free Split)

> **Note:** Adam's final mini-batch loss (`0.007622` on 2,500 random points) and L-BFGS's full-dataset chunked loss (`0.002324` on all 5,000 training points) are evaluated on different batch sizes; the five reserved-snapshot evaluation metrics below are directly comparable because both models are evaluated on the exact same unseen snapshots `(0, 50, 100, 150, 199)`.

| Metric | Adam (`pinn_cylinder_lowest_train_loss.pt`) | L-BFGS (`pinn_cylinder_lbfgs_finetuned.pt`) | Improvement |
|---|---|---|---|
| Training Loss | `0.007234` (2,500 mini-batch) | `0.002324` (5,000 full-dataset) | Not directly comparable (different batch sizes) |
| Mean `rel_l2_u` (5 reserved snapshots) | `0.0651` (`6.51%`) | `0.0395` (`3.95%`) | -2.56 pts |
| Mean `rel_l2_v` (5 reserved snapshots) | `0.3094` (`30.94%`) | `0.1457` (`14.57%`) | -16.37 pts |
| Mean `rel_l2_p_centered` (5 reserved snapshots) | `0.3532` (`35.32%`) | `0.2499` (`24.99%`) | -10.33 pts |

---

## 8. Five-Snapshot Evaluation Results (Leakage-Free Reserved Snapshots)

> **Evaluation Notes:**
> - Snapshots `(0, 50, 100, 150, 199)` were strictly excluded from training observations (`0%` temporal overlap).
> - Pressure errors (`rel_l2_p_centered`) are mean-centered independently for each evaluated snapshot, which removes snapshot-wise constant pressure offsets.

| Snapshot | Time $t$ | `rel_l2_u` (Adam → L-BFGS) | `rel_l2_v` (Adam → L-BFGS) | `rel_l2_p_centered` (Adam → L-BFGS) |
|---|---|---|---|---|
| `0` | `0.0` | `0.0938` → `0.0742` | `0.6709` → `0.3370` | `0.5894` → `0.4982` |
| `50` | `5.0` | `0.0510` → `0.0258` | `0.1573` → `0.0820` | `0.2858` → `0.1488` |
| `100` | `10.0` | `0.0398` → `0.0277` | `0.1839` → `0.0777` | `0.2179` → `0.1773` |
| `150` | `15.0` | `0.0490` → `0.0248` | `0.1927` → `0.0773` | `0.2556` → `0.1569` |
| `199` | `19.9` | `0.0918` → `0.0450` | `0.3422` → `0.1544` | `0.4172` → `0.2684` |

---

## 9. Unit & Physics Tests
Command: `.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py`  
Result: **21 passed in 8.09s**
- `test_load_config` — PASSED
- `test_data_loader_synthetic_mat` — PASSED
- `test_data_loader_missing_file` — PASSED
- `test_samplers_shapes_and_bounds` — PASSED
- `test_streamfunction_continuity_is_exact` — PASSED
- `test_navier_stokes_exact_analytical_poiseuille` — PASSED
- `test_navier_stokes_exact_analytical_taylor_green[streamfunction]` — PASSED *(unsteady, nonlinear convection, pressure, viscous, and exact continuity)*
- `test_navier_stokes_exact_analytical_taylor_green[primitive]` — PASSED *(unsteady, nonlinear convection, pressure, viscous, and continuity)*
- `test_loss_backward_step_on_available_device` — PASSED
- `test_train_pinn_checkpoint_and_resume` — PASSED
- `test_chunked_lbfgs_uneven_gradient_equivalence` — PASSED
- `test_rng_state_save_and_restore` — PASSED
- `test_resume_legacy_checkpoint_without_optimizer_state` — PASSED
- `test_lbfgs_only_requires_resume` — PASSED
- `test_train_pinn_does_not_save_adam_optimizer_after_lbfgs` — PASSED
- `test_lowest_train_loss_matches_post_update_weights` — PASSED
- `test_evaluate_checkpoint_uses_checkpoint_architecture_over_yaml` — PASSED
- `test_evaluate_checkpoint_legacy_without_config` — PASSED
- `test_evaluate_checkpoint_invalid_args` — PASSED
- `test_training_sampler_excludes_reserved_snapshots` — PASSED
- `test_training_sampler_raises_if_insufficient_eligible_points` — PASSED

---

## 10. Generated Plots & Checkpoints (Local Only, Uncommitted)
- **Checkpoints (`checkpoints/fluid_flow/`):**
  - `pinn_cylinder_epoch_1000.pt` ... `pinn_cylinder_epoch_5000.pt`
  - `pinn_cylinder_lowest_train_loss.pt` (`epoch = 4972`, `best_train_loss = 0.007234`)
  - `pinn_cylinder.pt` (Epoch `5000` Adam final)
  - `pinn_cylinder_lbfgs_finetuned.pt` (Chunked full-dataset L-BFGS fine-tuned model)
- **Plots (`results/fluid_flow/`):**
  - `wake_snapshot_0_comparison.png`
  - `wake_snapshot_50_comparison.png`
  - `wake_snapshot_100_comparison.png`
  - `wake_snapshot_150_comparison.png`
  - `wake_snapshot_199_comparison.png`
  - `temporal_probes.png` *(generated from `pinn_cylinder_best_adam.pt`)*

---

## 11. Known Limitations and Future Work
- **CUDA Reproducibility (Warm-Start Only):** Checkpoints restore Python, NumPy, CPU, and CUDA RNG states, but `torch.use_deterministic_algorithms(True)` is not enabled, so CUDA resume is a reproducible warm-start rather than guaranteed bit-exact continuation.
- **Boundary & Initial Conditions:** Cylinder no-slip, inlet/outlet BCs, and $t = 0$ ICs are not enforced (`boundary = 0.0`, `initial = 0.0`); extending the domain upstream with non-zero BC/IC weights is needed to reduce edge errors at $t = 0.0$ and $t = 19.9$.
- **Remaining Evaluation Work:** Regenerating `temporal_probes.png` for `pinn_cylinder_lbfgs_finetuned.pt` and adding global (cross-snapshot) pressure centering remain future work.
