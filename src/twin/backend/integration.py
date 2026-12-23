
"""Integration status for the AeroTwin PINN modules.

Module 4 benchmark data is displayed separately from live model inference.
"""

from pathlib import Path
import json


# integration.py is located at repo/src/twin/backend/integration.py
ROOT = Path(__file__).resolve().parents[3]

BENCHMARK_FILE = ROOT / "aerotwin_module_integration.json"


MODULES = [
    {
        "id": "core_burgers",
        "name": "Module 1 - Core PINN (Burgers)",
        "owner": "Sufia Nasreen",
        "result_files": [
            "outputs/burgers/burgers_metrics.json",
            "results/core/burgers_metrics.json",
            "results/core/evaluation_results.json",
        ],
        "expected_metrics": [
            "relative_l2_error",
            "rmse",
            "max_abs_error",
        ],
    },
    {
        "id": "wing_beam",
        "name": "Module 2 - Wing-Spar Beam",
        "owner": "Varsha",
        "result_files": [
            "results/beam/forward_results.json",
        ],
        "expected_metrics": [
            "rel_L2_deflection",
            "rel_L2_moment",
            "tip_deflection_error",
            "train_seconds",
        ],
    },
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
    },
]


def load_json(path: Path):
    """Load a JSON file and return its contents."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def find_result_file(relative_paths):
    """Return the first existing result file."""
    for relative_path in relative_paths:
        path = ROOT / relative_path
        if path.is_file():
            return path
    return None


def get_fluid_flow_benchmark():
    """Read the supplied Module 4 benchmark summary, if available."""
    if not BENCHMARK_FILE.is_file():
        return None

    try:
        benchmark = load_json(BENCHMARK_FILE)
        modules = benchmark.get("modules", {})
        fluid_flow = modules.get("fluid_flow")

        if isinstance(fluid_flow, dict):
            return fluid_flow

    except (OSError, json.JSONDecodeError, AttributeError):
        return None

    return None


def get_module_status():
    output = []

    for module in MODULES:
        result_path = find_result_file(module["result_files"])

        # Prefer a module's own runtime result JSON when present.
        if result_path is not None:
            try:
                results = load_json(result_path)

                output.append({
                    "id": module["id"],
                    "name": module["name"],
                    "owner": module["owner"],
                    "status": "available",
                    "result_type": "runtime_metrics",
                    "source": str(result_path.relative_to(ROOT)),
                    "results": results,
                })

            except (OSError, json.JSONDecodeError):
                output.append({
                    "id": module["id"],
                    "name": module["name"],
                    "owner": module["owner"],
                    "status": "invalid_result_file",
                    "source": str(result_path),
                    "expected_metrics": module["expected_metrics"],
                    "message": "The result file exists but could not be read as valid JSON.",
                })

            continue

        # Module 4 has a supplied benchmark summary rather than a
        # conventional runtime evaluation JSON.
        if module["id"] == "fluid_flow":
            benchmark_results = get_fluid_flow_benchmark()

            if benchmark_results is not None:
                output.append({
                    "id": module["id"],
                    "name": module["name"],
                    "owner": module["owner"],
                    "status": "available",
                    "result_type": "benchmark_summary",
                    "source": "aerotwin_module_integration.json - supplied benchmark summary",
                    "results": benchmark_results,
                    "message": (
                        "These are supplied benchmark results, not live "
                        "inference from the running dashboard."
                    ),
                })
                continue

        output.append({
            "id": module["id"],
            "name": module["name"],
            "owner": module["owner"],
            "status": "awaiting_results",
            "expected_metrics": module["expected_metrics"],
            "message": "Waiting for the module's result JSON file.",
        })

    available_count = sum(
        item["status"] == "available" for item in output
    )

    return {
        "project": "AeroTwin PINNs",
        "team": "Group 38",
        "modules": output,
        "total_modules": len(output),
        "available_modules": available_count,
    }
