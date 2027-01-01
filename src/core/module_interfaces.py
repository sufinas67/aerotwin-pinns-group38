"""Shared Module Interface Contracts for AeroTwin: PINNs (Group 38)
Maintainer: Sufia Nasreen (Team Lead, intern-sufia)
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class ModuleContract:
    """Expected layout and handoff metadata for each repository module."""

    module_id: str
    directory: str
    branch_prefix: str
    required_artifacts: List[str]
    validation_metric: str


MODULE_CONTRACTS: Dict[str, ModuleContract] = {
    "core": ModuleContract(
        module_id="module-1-core",
        directory="src/core",
        branch_prefix="intern-sufia",
        required_artifacts=[
            "burgers_pinn.py",
            "evaluate_burgers.py",
            "visualize_burgers.py",
            "milestone_check.py",
            "run_benchmarks.py",
        ],
        validation_metric="relative_l2_error_vs_cole_hopf",
    ),
    "beam": ModuleContract(
        module_id="module-2-beam",
        directory="src/beam",
        branch_prefix="intern-varsha",
        required_artifacts=[
            "results/beam/forward_results.json",
        ],
        validation_metric="deflection_l2_error",
    ),
    "twin": ModuleContract(
        module_id="module-3-twin",
        directory="src/twin",
        branch_prefix="intern-piyush",
        required_artifacts=[
            "backend/main.py",
            "backend/train_pinn.py",
            "frontend/src/App.jsx",
        ],
        validation_metric="state_reconstruction_rmse",
    ),
    "flow": ModuleContract(
        module_id="module-4-flow",
        directory="src/fluid_flow",
        branch_prefix="intern-paresh",
        required_artifacts=[
            "physics.py",
            "train.py",
            "evaluate.py",
            "results/fluid_flow/fluid_flow_metrics.json",
        ],
        validation_metric="rel_l2_u_v_p_centered",
    ),
}


def summarize_contracts() -> List[dict]:
    """Return serializable contract definitions for PR reviews and logs."""
    return [
        {
            "module": key,
            "directory": contract.directory,
            "branch_prefix": contract.branch_prefix,
            "required_artifacts": contract.required_artifacts,
            "validation_metric": contract.validation_metric,
        }
        for key, contract in MODULE_CONTRACTS.items()
    ]


if __name__ == "__main__":
    for item in summarize_contracts():
        print(f"{item['module']} ({item['directory']}): {item['validation_metric']}")
