"""
Consolidated Benchmark & Verification Runner for AeroTwin: PINNs
Module 1 — Core PINN + Burgers Validation (Group 38)
Author: Sufia Nasreen (Team Lead, intern-sufia)
"""

import argparse
import json
from pathlib import Path

from burgers_pinn import train_burgers_pinn
from evaluate_burgers import evaluate_model
from milestone_check import check_repo_readiness
from module_interfaces import summarize_contracts
from visualize_burgers import generate_burgers_diagnostics


def run_core_suite(epochs: int = 1000, output_dir: str = "outputs/burgers", skip_plots: bool = False) -> dict:
    """Execute training, L2 validation, optional diagnostics, and readiness checks."""
    model = train_burgers_pinn(epochs=epochs)
    metrics = evaluate_model(model)

    artifacts = []
    if not skip_plots:
        diag = generate_burgers_diagnostics(model, output_dir=output_dir)
        artifacts = diag.get("artifacts", [])

    report = {
        "branch": "intern-sufia",
        "epochs": epochs,
        "metrics": metrics,
        "artifacts": artifacts,
        "readiness": check_repo_readiness("."),
        "contracts": summarize_contracts(),
    }

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_file = out_path / "benchmark_summary.json"
    summary_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["summary_file"] = str(summary_file)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AeroTwin Module 1 core benchmarks.")
    parser.add_argument("--epochs", type=int, default=1000, help="Training epochs for BurgersPINN")
    parser.add_argument("--output-dir", type=str, default="outputs/burgers", help="Output artifact directory")
    parser.add_argument("--skip-plots", action="store_true", help="Skip matplotlib figure generation")
    args = parser.parse_args()

    result = run_core_suite(
        epochs=args.epochs,
        output_dir=args.output_dir,
        skip_plots=args.skip_plots,
    )
    print(json.dumps(result["metrics"], indent=2))
    print(f"Saved summary: {result['summary_file']}")


if __name__ == "__main__":
    main()
