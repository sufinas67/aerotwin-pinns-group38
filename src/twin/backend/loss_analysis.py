
"""
AeroTwin - Loss Weighting Analysis

Studies how different weights affect PINN loss components.
"""

import math


def calculate_total_loss(
    data_loss,
    physics_loss,
    boundary_loss,
    data_weight=1.0,
    physics_weight=1.0,
    boundary_weight=1.0
):
    """Calculate weighted PINN total loss."""

    values = [
        data_loss, physics_loss, boundary_loss,
        data_weight, physics_weight, boundary_weight
    ]

    if not all(math.isfinite(float(x)) for x in values):
        raise ValueError("All loss values and weights must be finite.")

    if any(float(x) < 0 for x in values):
        raise ValueError("Loss values and weights cannot be negative.")

    total = (
        data_weight * data_loss
        + physics_weight * physics_loss
        + boundary_weight * boundary_loss
    )

    return round(total, 6)


def analyze_loss_weights(experiments):
    """Compare multiple loss-weight experiments."""

    if not experiments:
        raise ValueError("At least one experiment is required.")

    results = []

    for experiment in experiments:
        name = experiment["name"]

        total = calculate_total_loss(
            data_loss=experiment["data_loss"],
            physics_loss=experiment["physics_loss"],
            boundary_loss=experiment["boundary_loss"],
            data_weight=experiment["data_weight"],
            physics_weight=experiment["physics_weight"],
            boundary_weight=experiment["boundary_weight"]
        )

        results.append({
            "name": name,
            "data_weight": experiment["data_weight"],
            "physics_weight": experiment["physics_weight"],
            "boundary_weight": experiment["boundary_weight"],
            "data_loss": experiment["data_loss"],
            "physics_loss": experiment["physics_loss"],
            "boundary_loss": experiment["boundary_loss"],
            "total_loss": total
        })

    best = min(results, key=lambda item: item["total_loss"])

    return {
        "experiments": results,
        "best_experiment": best["name"],
        "lowest_total_loss": best["total_loss"]
    }


if __name__ == "__main__":

    # Demonstration experiments, not trained model results.
    experiments = [
        {
            "name": "Experiment A",
            "data_loss": 0.20,
            "physics_loss": 0.80,
            "boundary_loss": 0.10,
            "data_weight": 1.0,
            "physics_weight": 1.0,
            "boundary_weight": 1.0
        },
        {
            "name": "Experiment B",
            "data_loss": 0.15,
            "physics_loss": 0.30,
            "boundary_loss": 0.08,
            "data_weight": 1.0,
            "physics_weight": 2.0,
            "boundary_weight": 1.0
        },
        {
            "name": "Experiment C",
            "data_loss": 0.25,
            "physics_loss": 0.20,
            "boundary_loss": 0.05,
            "data_weight": 1.0,
            "physics_weight": 0.5,
            "boundary_weight": 1.0
        }
    ]

    report = analyze_loss_weights(experiments)

    print("AEROTWIN LOSS WEIGHTING ANALYSIS")
    print("================================")

    for item in report["experiments"]:
        print(item["name"], "Total Loss:", item["total_loss"])

    print("Best experiment:", report["best_experiment"])
    print("Lowest total loss:", report["lowest_total_loss"])
