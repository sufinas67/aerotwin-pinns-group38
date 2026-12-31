"""Minimal JSON integration adapter for Module 4 (Fluid Flow).

Converts ``results/fluid_flow/fluid_flow_metrics.json`` into the Module 3
``results/fluid_flow/evaluation_summary.json`` schema without importing PyTorch
or modifying PINN training/evaluation logic.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

DEFAULT_METRICS_PATH = Path("results/fluid_flow/fluid_flow_metrics.json")
DEFAULT_OUTPUT_PATH = Path("results/fluid_flow/evaluation_summary.json")

REQUIRED_METRIC_KEYS = (
    "relative_l2_u",
    "relative_l2_v",
    "relative_l2_p_centered",
)

METRIC_KEY_MAP = {
    "relative_l2_u": "rel_l2_u",
    "relative_l2_v": "rel_l2_v",
    "relative_l2_p_centered": "rel_l2_p_centered",
}

PRESERVED_METADATA_KEYS = (
    "module_name",
    "model_name",
    "reynolds_number",
    "dataset_information",
    "reserved_evaluation_snapshots",
    "mean_training_time_seconds",
    "peak_gpu_memory_mb",
    "evaluation_methodology",
    "limitations",
)


def _validate_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Metric '{field_name}' must be a numeric value, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"Metric '{field_name}' must be finite, got {value!r}.")
    return numeric


def load_fluid_flow_metrics(metrics_path: str | Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Load and validate the raw Module 4 metrics JSON file."""
    path = Path(metrics_path)
    if not path.is_file():
        raise FileNotFoundError(f"Module 4 metrics file not found: {path}")

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in Module 4 metrics file {path}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Module 4 metrics file {path} must contain a JSON object at top level.")

    return raw


def _extract_stage_metrics(raw: dict[str, Any], section_name: str) -> dict[str, float]:
    if section_name not in raw:
        raise KeyError(f"Missing required section '{section_name}' in Module 4 metrics JSON.")
    section = raw[section_name]
    if not isinstance(section, dict):
        raise ValueError(f"Section '{section_name}' must be a JSON object.")

    extracted: dict[str, float] = {}
    for key in REQUIRED_METRIC_KEYS:
        if key not in section:
            raise KeyError(f"Missing required metric '{section_name}.{key}' in Module 4 metrics JSON.")
        extracted[key] = _validate_finite_number(section[key], f"{section_name}.{key}")
    return extracted


def build_evaluation_summary(metrics_path: str | Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Build Module 3-compatible evaluation_summary payload from fluid_flow_metrics.json."""
    raw = load_fluid_flow_metrics(metrics_path)
    adam_validated = _extract_stage_metrics(raw, "adam_metrics")
    lbfgs_validated = _extract_stage_metrics(raw, "lbfgs_metrics")

    summary: dict[str, Any] = {
        "module_id": "fluid_flow",
    }
    for key in PRESERVED_METADATA_KEYS:
        if key in raw:
            summary[key] = raw[key]

    # Top-level keys expected by Module 3 integration.py (final L-BFGS model metrics)
    for src_key, dst_key in METRIC_KEY_MAP.items():
        summary[dst_key] = lbfgs_validated[src_key]

    # Preserve complete original Adam and L-BFGS sections (including per_snapshot if present)
    adam_section = dict(raw["adam_metrics"])
    adam_section.update(adam_validated)
    lbfgs_section = dict(raw["lbfgs_metrics"])
    lbfgs_section.update(lbfgs_validated)

    summary["adam_metrics"] = adam_section
    summary["lbfgs_metrics"] = lbfgs_section
    summary["source_metrics_file"] = Path(metrics_path).as_posix()
    return summary


def write_evaluation_summary(
    metrics_path: str | Path = DEFAULT_METRICS_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> Path:
    """Write the Module 3-compatible evaluation_summary.json file and return its path."""
    summary = build_evaluation_summary(metrics_path=metrics_path)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out_file


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate results/fluid_flow/evaluation_summary.json from fluid_flow_metrics.json."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Path to source fluid_flow_metrics.json.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to output evaluation_summary.json.",
    )
    args = parser.parse_args(argv)
    out_path = write_evaluation_summary(metrics_path=args.input, output_path=args.output)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
