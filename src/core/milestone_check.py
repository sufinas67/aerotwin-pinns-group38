"""
Milestone Readiness & Repository Structure Check
AeroTwin: PINNs (Group 38) — Dec 17 Milestone
Author: Sufia Nasreen (Team Lead)
"""

import json
from pathlib import Path


EXPECTED_MODULES = {
    "module_1_core": {
        "branch": "intern-sufia",
        "dir": "src/core",
        "expected_files": [
            "src/core/burgers_pinn.py",
            "src/core/evaluate_burgers.py",
            "src/core/visualize_burgers.py",
        ],
    },
    "module_2_beam": {
        "branch": "intern-<beam-owner>",
        "dir": "src/beam",
        "expected_files": [],
    },
    "module_3_twin": {
        "branch": "intern-<twin-owner>",
        "dir": "src/twin",
        "expected_files": [],
    },
    "module_4_flow": {
        "branch": "intern-<flow-owner>",
        "dir": "src/flow",
        "expected_files": [],
    },
}


def check_repo_readiness(repo_root: str = ".") -> dict:
    """Verify core files exist and report directory status across all four modules."""
    root = Path(repo_root)
    report = {
        "milestone": "Dec 17 PR & Module Sync",
        "core_files_present": {},
        "module_directories": {},
        "ready_for_core_pr": True,
    }

    for mod_name, cfg in EXPECTED_MODULES.items():
        mod_dir = root / cfg["dir"]
        report["module_directories"][mod_name] = mod_dir.exists()

        if cfg["expected_files"]:
            for file_path in cfg["expected_files"]:
                exists = (root / file_path).exists()
                report["core_files_present"][file_path] = exists
                if not exists:
                    report["ready_for_core_pr"] = False

    return report


if __name__ == "__main__":
    summary = check_repo_readiness()
    print(json.dumps(summary, indent=2))
