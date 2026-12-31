"""
Shared Module Interface Contracts for AeroTwin: PINNs (Group 38)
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
        ],
        validation_metric="relative_l2_error_vs_cole_hopf",
    ),
    "beam": ModuleContract(
        module_id="module-2-beam",
        directory="src/beam",
        branch_prefix="intern-",
        required_artifacts=["beam_pinn.py", "evaluate_beam.py"],
        validation_metric="deflection_l2_error",
    ),
    "twin": ModuleContract(
        module_id="module-3-twin",
        directory="src/twin",
        branch_prefix="intern-",
        required_artifacts=["twin_sync.py", "state_metrics.py"],
        validation_metric="state_reconstruction_rmse",
    ),
    "flow": ModuleContract(
        module_id="module-4-flow",
        directory="src/flow",
        branch_prefix="intern-",
        required_artifacts=["flow_pinn.py", "wake_validation.py"],
        validation_metric="velocity_field_l2_error",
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
