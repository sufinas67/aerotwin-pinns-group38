def physics_residual_placeholder(u_x: float, u_xx: float, alpha: float = 0.01) -> float:
    return u_x - alpha * u_xx


if __name__ == "__main__":
    print(f"Baseline residual: {physics_residual_placeholder(0.05, 2.0):.6f}")
