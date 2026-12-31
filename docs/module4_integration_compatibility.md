# Module 4 (Fluid Flow) — Team Integration Compatibility Audit & Adapter Design

- **Repository:** `sufinas67/aerotwin-pinns-group38`
- **Audited Branch:** `intern-paresh` (HEAD `f238377`)
- **Compared Remote Branches:** `origin/main` (`88d5dbf`), `origin/intern-sufia` (`57f718e`), `origin/intern-piyush` (`9d9db18`), `origin/intern-varsha` (`bfbb696`)
- **Status:** Adapter implemented (`src/fluid_flow/integration_adapter.py`) and output generated (`results/fluid_flow/evaluation_summary.json`).

---

## 1. Existing Architecture

### Module 4 (`intern-paresh`)
- **Python Package (`src/fluid_flow/`):**
  - `__init__.py` (exports `FluidFlowConfig`, `load_config`)
  - `config.py`, `data_loader.py`, `sampler.py`, `model.py`, `physics.py`, `losses.py`, `train.py`, `evaluate.py`, `vorticity.py`
- **Configuration & Tests:** `configs/fluid_flow.yaml`, `tests/test_fluid_flow.py` (`24` passing tests)
- **Exported Metrics JSON:** `results/fluid_flow/fluid_flow_metrics.json`
- **Standalone Frontend (`showcase/`):** React + Vite + Tailwind CSS + Plotly.js + Lucide React (`7` tabs including `Wake Dynamics`, PDF report export, CSV metrics export), reading static JSON (`showcase/src/data/projectData.json`, `vorticityData.json`) and static PNGs (`showcase/public/results/*.png`).

### Team Integration Context (Observed on Remote Branches)
- **Module 1 (`origin/intern-sufia`):** Defines `src/core/module_interfaces.py` (`MODULE_CONTRACTS` dataclass registry).
- **Module 3 (`origin/intern-piyush`):** Defines the unified Digital Twin backend (`src/twin/backend/main.py`, `src/twin/backend/integration.py`) serving `GET /api/integration/modules` by reading per-module result JSON files from disk, with fallback to `aerotwin_module_integration.json`. Its `requirements.txt` contains only `fastapi`, `uvicorn`, and `numpy` (no `torch` or `scipy`).

---

## 2. Expected Integration Interface

### From Module 1 (`origin/intern-sufia:src/core/module_interfaces.py`)
```python
"flow": ModuleContract(
    module_id="module-4-flow",
    directory="src/flow",
    branch_prefix="intern-",
    required_artifacts=["flow_pinn.py", "wake_validation.py"],
    validation_metric="velocity_field_l2_error",
)
```

### From Module 3 (`origin/intern-piyush:src/twin/backend/integration.py`)
```python
{
    "id": "fluid_flow",
    "name": "Module 4 - Fluid Flow (2D Cylinder Wake)",
    "owner": "Paresh",
    "result_files": [
        "results/fluid_flow/evaluation_summary.json",
        "results/fluid_flow/metrics.json",
    ],
    "expected_metrics": [
        "rel_l2_u",
        "rel_l2_v",
        "rel_l2_p_centered",
    ],
}
```
- `src/twin/backend/main.py` exposes `GET /api/integration/modules` -> `get_module_status()`, which checks `result_files` first (`result_type: "runtime_metrics"`), and only falls back to `aerotwin_module_integration.json` (`result_type: "benchmark_summary"`) if neither file exists.

---

## 3. Actual Module 4 Interface

- **Directory:** `src/fluid_flow/` (not `src/flow/`)
- **Python Entry Points:**
  - `python -m src.fluid_flow.train --config configs/fluid_flow.yaml` (`--resume`, `--lbfgs-only`)
  - `python -m src.fluid_flow.evaluate --config configs/fluid_flow.yaml --checkpoint <path> --snapshot <idx>` (prints metrics to stdout and saves PNGs; does not write JSON)
  - `python -m src.fluid_flow.vorticity` (writes `showcase/src/data/vorticityData.json`)
  - Callable Python API: `load_config` (`src/fluid_flow/config.py`), `evaluate_checkpoint` (`src/fluid_flow/evaluate.py`), `compute_vorticity_from_points` / `generate_vorticity_payload` (`src/fluid_flow/vorticity.py`).
- **Metrics JSON Output:** `results/fluid_flow/fluid_flow_metrics.json` containing nested `adam_metrics` and `lbfgs_metrics` (`relative_l2_u`, `relative_l2_v`, `relative_l2_p_centered`).

---

## 4. Identified Mismatches

| Area | Expected by Team Contracts | Actual in Module 4 (`intern-paresh`) | Impact |
|---|---|---|---|
| **Module Directory** | `src/flow` (`module_interfaces.py`) | `src/fluid_flow` (matches Module 3 `id: "fluid_flow"`) | `module_interfaces.py` check would fail if run against `src/fluid_flow` |
| **Required Filenames** | `flow_pinn.py`, `wake_validation.py` (`module_interfaces.py`) | `model.py`, `physics.py`, `train.py`, `evaluate.py`, `vorticity.py` | Artifact contract mismatch in `module_interfaces.py` |
| **Metrics JSON Path** | `results/fluid_flow/evaluation_summary.json` or `results/fluid_flow/metrics.json` (`integration.py`) | `results/fluid_flow/fluid_flow_metrics.json` | Module 3 skips `fluid_flow_metrics.json` and falls back to `aerotwin_module_integration.json` |
| **Metric Key Names & Nesting** | Top-level `rel_l2_u`, `rel_l2_v`, `rel_l2_p_centered` | Nested `lbfgs_metrics.relative_l2_u`, `relative_l2_v`, `relative_l2_p_centered` | Direct key lookup in unified UI/backend fails without mapping |
| **Stale Benchmark Snapshot** | `aerotwin_module_integration.json` lists `tests.passed: 21` and `results/wake_snapshot_*.png` | `24` passing tests; PNGs in `results/fluid_flow/` (or `showcase/public/results/`) | Stale test count and wrong PNG relative path in fallback JSON |
| **Runtime Dependencies** | Module 3 backend (`fastapi`, `uvicorn`, `numpy` only) | Module 4 Python code requires `torch`, `scipy`, `pyyaml`, `matplotlib` | Module 3 should consume JSON artifacts rather than importing PyTorch directly |

---

## 5. Implemented Adapter Design (`src/fluid_flow/integration_adapter.py`)

To achieve clean integration **without modifying other members' modules, breaking `src/fluid_flow/`, or adding backend dependencies**:

1. **Minimal JSON Adapter (`src/fluid_flow/integration_adapter.py`):**
   - Uses only Python standard library modules (`json`, `math`, `pathlib`, `argparse`) — **never imports PyTorch**.
   - Reads `results/fluid_flow/fluid_flow_metrics.json`, validates finite numeric metrics in both `adam_metrics` and `lbfgs_metrics` (raising clear `FileNotFoundError`, `ValueError`, or `KeyError` on malformed inputs), and writes `results/fluid_flow/evaluation_summary.json`.
   - Exposes top-level `rel_l2_u`, `rel_l2_v`, and `rel_l2_p_centered` (from `lbfgs_metrics`) expected by Module 3's `src/twin/backend/integration.py`, while preserving the full `adam_metrics` and `lbfgs_metrics` sections without inserting fabricated values or hardcoded test counts.
2. **Team-Lead Updates Recommended on `main` (Post-PR #1 Merge):**
   - Update `src/core/module_interfaces.py` (`directory="src/fluid_flow"`, `required_artifacts=["train.py", "evaluate.py", "vorticity.py"]`, `validation_metric="rel_l2_u"`).
   - Optionally add `"results/fluid_flow/fluid_flow_metrics.json"` to `MODULES[2]["result_files"]` in `src/twin/backend/integration.py` and refresh `aerotwin_module_integration.json` (`tests.passed: 29`, `results/fluid_flow/...`).

---

## 6. Execution Command & Integration Usage Example

```powershell
# Generate results/fluid_flow/evaluation_summary.json from fluid_flow_metrics.json
.\.venv\Scripts\python.exe -m src.fluid_flow.integration_adapter
```

```python
from src.fluid_flow.integration_adapter import build_evaluation_summary, write_evaluation_summary

# Pure-JSON transformation (no torch/CUDA required; safe for Module 3 backend)
summary = build_evaluation_summary(
    metrics_path="results/fluid_flow/fluid_flow_metrics.json",
)
write_evaluation_summary(
    metrics_path="results/fluid_flow/fluid_flow_metrics.json",
    output_path="results/fluid_flow/evaluation_summary.json",
)
```

---

## 7. Generated JSON Output Structure (`results/fluid_flow/evaluation_summary.json`)

```json
{
  "module_id": "fluid_flow",
  "module_name": "Module 4: Fluid Flow",
  "model_name": "CylinderPINN (8x32 tanh MLP, Streamfunction-Pressure)",
  "reynolds_number": 100.0,
  "rel_l2_u": 0.0395,
  "rel_l2_v": 0.1457,
  "rel_l2_p_centered": 0.2499,
  "adam_metrics": { "relative_l2_u": 0.0651, "relative_l2_v": 0.3094, "relative_l2_p_centered": 0.3532 },
  "lbfgs_metrics": { "relative_l2_u": 0.0395, "relative_l2_v": 0.1457, "relative_l2_p_centered": 0.2499 },
  "source_metrics_file": "results/fluid_flow/fluid_flow_metrics.json"
}
```

---

## 8. Required Files and Dependencies

- **Committed Code & Config:** `src/fluid_flow/*.py`, `configs/fluid_flow.yaml`, `tests/test_fluid_flow.py`, `results/fluid_flow/fluid_flow_metrics.json`
- **Python Dependencies (`.venv`):** `torch`, `numpy`, `scipy`, `pyyaml`, `matplotlib`, `pytest`
- **Runtime-Only Local Artifacts (if re-running training/evaluation):** `data/raw/cylinder_nektar_wake.mat`, `checkpoints/fluid_flow/pinn_cylinder_lbfgs_finetuned.pt`
- **Frontend Showcase (`showcase/`):** Node.js + Vite (`react`, `plotly.js-dist-min`, `lucide-react`, `jspdf`, `jspdf-autotable`, `tailwindcss`)

---

## 9. Integration Test Plan

1. **Unit & Schema Test (`tests/test_fluid_flow.py`):** Verify `build_evaluation_summary` produces valid JSON with top-level `rel_l2_u`, `rel_l2_v`, `rel_l2_p_centered` matching `results/fluid_flow/fluid_flow_metrics.json`.
2. **Module 3 Compatibility Check:** Verify `get_module_status()` (from `src/twin/backend/integration.py`) detects `results/fluid_flow/evaluation_summary.json` with `status == "available"` and `result_type == "runtime_metrics"` without importing `torch`.
3. **Regression Suite:** Re-run `.\.venv\Scripts\python.exe -m pytest -v tests/test_fluid_flow.py`, `npm run build` in `showcase/`, and `git diff --check`.
