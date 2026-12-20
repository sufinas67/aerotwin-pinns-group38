"""
Final Release & PR Integration Checklist for AeroTwin: PINNs
Target Completion: December 24 (Group 38)
Author: Sufia Nasreen (Team Lead, intern-sufia)
"""

import json
from pathlib import Path
from typing import Dict, List

from milestone_check import check_repo_readiness
from module_interfaces import MODULE_CONTRACTS


REQUIRED_CORE_SCRIPTS = [
    "src/core/burgers_pinn.py",
    "src/core/evaluate_burgers.py",
    "src/core/visualize_burgers.py",
    "src/core/milestone_check.py",
    "src/core/module_interfaces.py",
    "src/core/run_benchmarks.py",
]


def build_release_report(repo_root: str = ".", summary_path: str = "outputs/burgers/benchmark_summary.json") -> Dict:
    """Compile final readiness status for Core Module 1 and cross-branch PRs."""
    root = Path(repo_root)
    script_status = {path: (root / path).exists() for path in REQUIRED_CORE_SCRIPTS}
    readiness = check_repo_readiness(repo_root)

    summary_file = root / summary_path
    has_benchmark_summary = summary_file.exists()

    branch_signoff: List[Dict[str, str]] = []
    for key, contract in MODULE_CONTRACTS.items():
        branch_signoff.append(
            {
                "module": key,
                "directory": contract.directory,
                "branch_pattern": contract.branch_prefix,
                "metric": contract.validation_metric,
                "status": "ready_for_review" if key == "core" else "pending_branch_sync",
            }
        )

    return {
        "target_date": "2026-12-24",
        "lead_branch": "intern-sufia",
        "all_core_scripts_present": all(script_status.values()),
        "core_scripts": script_status,
        "benchmark_summary_present": has_benchmark_summary,
        "milestone_readiness": readiness,
        "modules": branch_signoff,
    }


if __name__ == "__main__":
    report = build_release_report()
    print(json.dumps(report, indent=2))
