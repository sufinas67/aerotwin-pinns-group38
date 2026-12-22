
"""
AeroTwin - Model Comparison Module
Compares PINN and Plain Neural Network predictions.
"""

import math


def calculate_metrics(actual, predicted):
    """Calculate MAE, RMSE and R2."""

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal lengths.")

    if len(actual) < 2:
        raise ValueError("At least two observations are required.")

    if not all(math.isfinite(float(x)) for x in actual + predicted):
        raise ValueError("All values must be finite numbers.")

    errors = [
        float(a) - float(p)
        for a, p in zip(actual, predicted)
    ]

    mae = sum(abs(error) for error in errors) / len(errors)

    mse = sum(error ** 2 for error in errors) / len(errors)
    rmse = math.sqrt(mse)

    mean_actual = sum(actual) / len(actual)

    total_variance = sum(
        (float(a) - mean_actual) ** 2 for a in actual
    )

    residual_variance = sum(error ** 2 for error in errors)

    r2 = (
        1 - residual_variance / total_variance
        if total_variance != 0
        else None
    )

    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4) if r2 is not None else None
    }


def compare_models(actual, pinn_predictions, nn_predictions):
    """Compare PINN and Plain NN performance."""

    pinn_metrics = calculate_metrics(actual, pinn_predictions)
    nn_metrics = calculate_metrics(actual, nn_predictions)

    return {
        "PINN": pinn_metrics,
        "Plain_NN": nn_metrics,
        "better_model": (
            "PINN"
            if pinn_metrics["RMSE"] < nn_metrics["RMSE"]
            else "Plain_NN"
            if pinn_metrics["RMSE"] > nn_metrics["RMSE"]
            else "Tie"
        )
    }


if __name__ == "__main__":

    # Temporary example data for testing only.
    actual = [100, 120, 140, 160, 180]

    pinn_predictions = [101, 119, 141, 159, 181]
    nn_predictions = [110, 115, 150, 170, 190]

    results = compare_models(
        actual,
        pinn_predictions,
        nn_predictions
    )

    print("AEROTWIN MODEL COMPARISON")
    print("=========================")
    print(results)
