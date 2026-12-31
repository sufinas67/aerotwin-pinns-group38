"""Unit and physics verification tests for Module 4 (Fluid Flow PINN)."""

from pathlib import Path

import numpy as np
import pytest
import scipy.io
import torch

from src.fluid_flow.config import (
    DataConfig,
    DomainConfig,
    FluidFlowConfig,
    LossWeightsConfig,
    ModelConfig,
    TrainingConfig,
    load_config,
)
from src.fluid_flow.data_loader import inspect_dataset, load_cylinder_wake_mat
from src.fluid_flow.evaluate import evaluate_checkpoint
from src.fluid_flow.losses import compute_total_loss
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.physics import compute_navier_stokes_residuals
from src.fluid_flow.sampler import (
    sample_collocation_points,
    sample_cylinder_boundary_points,
    sample_training_points,
)
from src.fluid_flow.train import (
    _capture_rng_states,
    _restore_rng_states,
    _seed_everything,
    compute_chunked_full_batch_loss,
    train_pinn,
)
from src.fluid_flow.vorticity import compute_pinn_vorticity, compute_vorticity_from_points


def _write_synthetic_wake_mat(path: Path, n_spatial: int = 25, n_time: int = 6) -> None:
    rng = np.random.default_rng(0)
    x_star = np.column_stack(
        [
            rng.uniform(1.0, 8.0, size=n_spatial),
            rng.uniform(-2.0, 2.0, size=n_spatial),
        ]
    )
    t_arr = np.linspace(0.0, 1.0, n_time).reshape(-1, 1)
    u_star = rng.normal(size=(n_spatial, 2, n_time))
    p_star = rng.normal(size=(n_spatial, n_time))
    scipy.io.savemat(
        str(path),
        {"X_star": x_star, "t": t_arr, "U_star": u_star, "p_star": p_star},
    )


def test_load_config() -> None:
    cfg = load_config("configs/fluid_flow.yaml")
    assert cfg.physics.reynolds_number == pytest.approx(100.0)
    assert cfg.physics.lambda1 == pytest.approx(1.0)
    assert cfg.physics.lambda2 == pytest.approx(0.01)
    assert cfg.physics.formulation == "streamfunction"
    assert cfg.domain.x_min < cfg.domain.x_max


def test_data_loader_synthetic_mat(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=25, n_time=6)

    ds = load_cylinder_wake_mat(mat_file)
    assert ds.n_spatial == 25
    assert ds.n_time == 6
    assert ds.total_points == 150
    assert ds.x.shape == (150, 1)
    assert ds.p.shape == (150, 1)

    summary = inspect_dataset(ds)
    assert summary["total_points"] == 150
    assert set(summary["stats"].keys()) == {"x", "y", "t", "u", "v", "p"}


def test_data_loader_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_cylinder_wake_mat(tmp_path / "missing.mat")


def test_samplers_shapes_and_bounds(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=20, n_time=5)
    ds = load_cylinder_wake_mat(mat_file)
    device = torch.device("cpu")

    x_tr, y_tr, t_tr, u_tr, v_tr = sample_training_points(ds, 32, device=device, seed=1)
    assert x_tr.shape == (32, 1)
    assert u_tr.shape == (32, 1)
    assert v_tr.shape == (32, 1)

    domain = DomainConfig()
    x_c, y_c, t_c = sample_collocation_points(domain, 64, device=device, seed=2)
    assert x_c.shape == (64, 1)
    assert x_c.requires_grad and y_c.requires_grad and t_c.requires_grad
    assert torch.all((x_c >= domain.x_min) & (x_c <= domain.x_max))
    assert torch.all((y_c >= domain.y_min) & (y_c <= domain.y_max))
    assert torch.all((t_c >= domain.t_min) & (t_c <= domain.t_max))

    x_b, y_b, t_b, u_b, v_b = sample_cylinder_boundary_points(
        40, domain.t_min, domain.t_max, device=device, radius=0.5, seed=3
    )
    radii = torch.sqrt(x_b**2 + y_b**2)
    assert torch.allclose(radii, torch.full_like(radii, 0.5), atol=1e-5)
    assert torch.all(u_b == 0.0) and torch.all(v_b == 0.0)


def test_streamfunction_continuity_is_exact() -> None:
    model = CylinderPINN(
        lb=(1.0, -2.0, 0.0),
        ub=(8.0, 2.0, 19.9),
        hidden_layers=3,
        hidden_units=16,
        formulation="streamfunction",
    )
    x = torch.linspace(1.5, 7.5, 16).view(-1, 1).requires_grad_(True)
    y = torch.linspace(-1.5, 1.5, 16).view(-1, 1).requires_grad_(True)
    t = torch.linspace(0.5, 10.0, 16).view(-1, 1).requires_grad_(True)

    fields = compute_navier_stokes_residuals(model, x, y, t)
    assert torch.allclose(fields.r_c, torch.zeros_like(fields.r_c), atol=1e-5)


def test_navier_stokes_exact_analytical_poiseuille() -> None:
    """Verify autograd PDE residuals vanish on an exact steady Poiseuille solution."""
    class _ExactPoiseuille(torch.nn.Module):
        formulation = "primitive"
        lambda1 = torch.tensor(1.0)
        lambda2 = torch.tensor(0.01)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
        ) -> torch.Tensor:
            # u(y) = 1 - y^2, v = 0, p(x) = -2 * nu * x => u_xx = -2, p_x = -2*nu => r_u = 0
            u = 1.0 - y**2
            v = torch.zeros_like(x)
            p = -2.0 * self.lambda2 * x
            return torch.cat([u, v, p], dim=1)

    x = torch.linspace(1.0, 5.0, 12).view(-1, 1).requires_grad_(True)
    y = torch.linspace(-1.0, 1.0, 12).view(-1, 1).requires_grad_(True)
    t = torch.linspace(0.0, 2.0, 12).view(-1, 1).requires_grad_(True)

    fields = compute_navier_stokes_residuals(_ExactPoiseuille(), x, y, t)  # type: ignore[arg-type]
    assert torch.allclose(fields.r_c, torch.zeros_like(fields.r_c), atol=1e-6)
    assert torch.allclose(fields.r_u, torch.zeros_like(fields.r_u), atol=1e-6)
    assert torch.allclose(fields.r_v, torch.zeros_like(fields.r_v), atol=1e-6)


@pytest.mark.parametrize("formulation", ["streamfunction", "primitive"])
def test_navier_stokes_exact_analytical_taylor_green(formulation: str) -> None:
    """Validate unsteady, nonlinear convective, pressure, and viscous terms via 2D Taylor-Green vortex."""
    nu = 0.05

    class _ExactTaylorGreen(torch.nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.formulation = mode
            self.lambda1 = torch.tensor(1.0, dtype=torch.float64)
            self.lambda2 = torch.tensor(nu, dtype=torch.float64)

        def forward(
            self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor
        ) -> torch.Tensor:
            decay_vel = torch.exp(-2.0 * self.lambda2 * t)
            decay_p = torch.exp(-4.0 * self.lambda2 * t)
            p = -0.25 * (torch.cos(2.0 * x) + torch.cos(2.0 * y)) * decay_p
            if self.formulation == "streamfunction":
                psi = torch.cos(x) * torch.cos(y) * decay_vel
                return torch.cat([psi, p], dim=1)
            u = -torch.cos(x) * torch.sin(y) * decay_vel
            v = torch.sin(x) * torch.cos(y) * decay_vel
            return torch.cat([u, v, p], dim=1)

    xs = torch.linspace(0.2, 2.8, 4, dtype=torch.float64)
    ys = torch.linspace(0.3, 2.7, 4, dtype=torch.float64)
    ts = torch.linspace(0.0, 3.0, 4, dtype=torch.float64)
    gx, gy, gt = torch.meshgrid(xs, ys, ts, indexing="ij")
    x = gx.reshape(-1, 1).requires_grad_(True)
    y = gy.reshape(-1, 1).requires_grad_(True)
    t = gt.reshape(-1, 1).requires_grad_(True)

    fields = compute_navier_stokes_residuals(_ExactTaylorGreen(formulation), x, y, t)  # type: ignore[arg-type]

    expected_u = -torch.cos(x) * torch.sin(y) * torch.exp(-2.0 * nu * t)
    expected_v = torch.sin(x) * torch.cos(y) * torch.exp(-2.0 * nu * t)
    assert torch.allclose(fields.u, expected_u, atol=1e-12)
    assert torch.allclose(fields.v, expected_v, atol=1e-12)
    assert torch.allclose(fields.r_c, torch.zeros_like(fields.r_c), atol=1e-12)
    assert torch.allclose(fields.r_u, torch.zeros_like(fields.r_u), atol=1e-12)
    assert torch.allclose(fields.r_v, torch.zeros_like(fields.r_v), atol=1e-12)


def test_loss_backward_step_on_available_device() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CylinderPINN(
        lb=(1.0, -2.0, 0.0),
        ub=(8.0, 2.0, 19.9),
        hidden_layers=3,
        hidden_units=16,
        formulation="streamfunction",
    ).to(device)

    x_d = torch.rand(16, 1, device=device) * 7.0 + 1.0
    y_d = torch.rand(16, 1, device=device) * 4.0 - 2.0
    t_d = torch.rand(16, 1, device=device) * 19.9
    u_d = torch.zeros(16, 1, device=device)
    v_d = torch.zeros(16, 1, device=device)

    x_c, y_c, t_c = sample_collocation_points(DomainConfig(), 32, device=device, seed=5)
    loss, metrics = compute_total_loss(
        model, LossWeightsConfig(), x_d, y_d, t_d, u_d, v_d, x_c, y_c, t_c
    )
    loss.backward()

    assert np.isfinite(metrics["loss_total"])
    assert any(p.grad is not None for p in model.parameters())


def _make_smoke_config(mat_path: Path, ckpt_dir: Path, epochs_adam: int = 2, use_lbfgs: bool = False) -> FluidFlowConfig:
    return FluidFlowConfig(
        seed=123,
        device="cpu",
        data=DataConfig(
            mat_path=str(mat_path),
            num_train_samples=16,
            num_collocation_samples=16,
        ),
        model=ModelConfig(hidden_layers=2, hidden_units=8),
        training=TrainingConfig(
            epochs_adam=epochs_adam,
            lr_adam=1e-3,
            batch_size=8,
            use_lbfgs=use_lbfgs,
            lbfgs_max_iter=3,
            log_interval=1,
            checkpoint_interval=2,
            checkpoint_dir=str(ckpt_dir),
            results_dir=str(ckpt_dir / "results"),
        ),
    )


def test_train_pinn_checkpoint_and_resume(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=10, n_time=4)
    ckpt_dir = tmp_path / "ckpts"

    cfg_stage1 = _make_smoke_config(mat_file, ckpt_dir, epochs_adam=2, use_lbfgs=False)
    final_path = train_pinn(cfg_stage1)

    periodic_ckpt = ckpt_dir / "pinn_cylinder_epoch_2.pt"
    lowest_ckpt = ckpt_dir / "pinn_cylinder_lowest_train_loss.pt"
    assert final_path.exists()
    assert periodic_ckpt.exists()
    assert lowest_ckpt.exists()

    ckpt_data = torch.load(periodic_ckpt, map_location="cpu", weights_only=False)
    assert {
        "model_state_dict",
        "optimizer_state_dict",
        "epoch",
        "best_train_loss",
        "seed",
        "rng_states",
        "lb",
        "ub",
        "config",
    }.issubset(ckpt_data.keys())
    assert ckpt_data["epoch"] == 2
    assert ckpt_data["seed"] == 123

    # Resume Adam for 2 more epochs
    cfg_stage2 = _make_smoke_config(mat_file, ckpt_dir, epochs_adam=4, use_lbfgs=False)
    resumed_path = train_pinn(cfg_stage2, resume_from=periodic_ckpt)
    resumed_data = torch.load(resumed_path, map_location="cpu", weights_only=False)
    assert resumed_data["epoch"] == 4

    # L-BFGS-only fine-tuning from Adam checkpoint (chunked full-dataset)
    lbfgs_path = train_pinn(cfg_stage2, resume_from=lowest_ckpt, lbfgs_only=True)
    assert lbfgs_path.name == "pinn_cylinder_lbfgs_finetuned.pt"
    assert lbfgs_path.exists()


def test_chunked_lbfgs_uneven_gradient_equivalence() -> None:
    """Verify sample-weighted chunked loss and gradients match full-batch objective for uneven chunks."""
    torch.manual_seed(7)
    model_full = CylinderPINN(
        lb=(1.0, -2.0, 0.0), ub=(8.0, 2.0, 19.9), hidden_layers=2, hidden_units=8
    )
    model_chunked = CylinderPINN(
        lb=(1.0, -2.0, 0.0), ub=(8.0, 2.0, 19.9), hidden_layers=2, hidden_units=8
    )
    model_chunked.load_state_dict(model_full.state_dict())

    weights = LossWeightsConfig(data=1.5, pde=0.7)
    # Deliberately uneven counts (10 data, 7 collocation) with chunk_size=4 -> [4,4,2] and [4,3]
    x_d = (torch.rand(10, 1) * 7.0 + 1.0)
    y_d = (torch.rand(10, 1) * 4.0 - 2.0)
    t_d = torch.rand(10, 1) * 19.9
    u_d = torch.randn(10, 1)
    v_d = torch.randn(10, 1)
    x_c, y_c, t_c = sample_collocation_points(DomainConfig(), 7, device=torch.device("cpu"), seed=9)

    loss_full, _ = compute_total_loss(model_full, weights, x_d, y_d, t_d, u_d, v_d, x_c, y_c, t_c)
    loss_full.backward()

    loss_chunked = compute_chunked_full_batch_loss(
        model_chunked, weights, x_d, y_d, t_d, u_d, v_d, x_c, y_c, t_c, chunk_size=4, backward=True
    )

    assert torch.allclose(loss_chunked, loss_full.detach(), atol=1e-6)
    for p_f, p_c in zip(model_full.parameters(), model_chunked.parameters()):
        if p_f.grad is None:
            assert p_c.grad is None
        else:
            assert p_c.grad is not None
            assert torch.allclose(p_c.grad, p_f.grad, atol=1e-6)


def test_rng_state_save_and_restore() -> None:
    """Verify Python, NumPy, and PyTorch RNG states restore identically."""
    import random

    _seed_everything(99)
    _ = random.random(), np.random.rand(), torch.rand(3)
    saved = _capture_rng_states()

    expected_py = random.random()
    expected_np = float(np.random.rand())
    expected_torch = torch.rand(4)

    # Mutate all RNGs
    _seed_everything(1)
    _ = random.random(), np.random.rand(), torch.rand(5)

    _restore_rng_states(saved)
    assert random.random() == expected_py
    assert float(np.random.rand()) == expected_np
    assert torch.equal(torch.rand(4), expected_torch)


def test_resume_legacy_checkpoint_without_optimizer_state(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=10, n_time=4)
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = _make_smoke_config(mat_file, ckpt_dir, epochs_adam=2, use_lbfgs=False)
    ds = load_cylinder_wake_mat(mat_file)
    lb, ub = ds.bounds
    model = CylinderPINN(lb=lb, ub=ub, hidden_layers=2, hidden_units=8)

    legacy_path = ckpt_dir / "legacy_adam.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "lb": lb,
            "ub": ub,
            "config": cfg,
            "epoch": 5000,
        },
        legacy_path,
    )

    out_path = train_pinn(cfg, resume_from=legacy_path, lbfgs_only=True)
    assert out_path.exists()


def test_lbfgs_only_requires_resume(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=10, n_time=4)
    cfg = _make_smoke_config(mat_file, tmp_path / "ckpts")

    with pytest.raises(ValueError, match="requires resume_from"):
        train_pinn(cfg, resume_from=None, lbfgs_only=True)


def test_train_pinn_does_not_save_adam_optimizer_after_lbfgs(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=10, n_time=4)
    cfg = _make_smoke_config(mat_file, tmp_path / "ckpts", epochs_adam=2, use_lbfgs=True)

    final_path = train_pinn(cfg)
    ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
    assert "optimizer_state_dict" not in ckpt


def test_lowest_train_loss_matches_post_update_weights(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=10, n_time=4)
    ckpt_dir = tmp_path / "ckpts"
    cfg = _make_smoke_config(mat_file, ckpt_dir, epochs_adam=1, use_lbfgs=False)

    train_pinn(cfg)
    lowest_ckpt = torch.load(
        ckpt_dir / "pinn_cylinder_lowest_train_loss.pt", map_location="cpu", weights_only=False
    )

    # Reconstruct exact epoch 1 batch under the same seed and verify recorded loss matches saved weights
    _seed_everything(cfg.seed)
    ds = load_cylinder_wake_mat(mat_file)
    device = torch.device("cpu")
    x_tr, y_tr, t_tr, u_tr, v_tr = sample_training_points(ds, cfg.data.num_train_samples, device=device, seed=cfg.seed)
    model = CylinderPINN(lb=lowest_ckpt["lb"], ub=lowest_ckpt["ub"], hidden_layers=2, hidden_units=8)
    model.load_state_dict(lowest_ckpt["model_state_dict"])

    perm = torch.randperm(x_tr.shape[0], device=device)[: cfg.training.batch_size]
    x_col, y_col, t_col = sample_collocation_points(cfg.domain, cfg.training.batch_size, device=device, seed=cfg.seed + 1)
    _, eval_metrics = compute_total_loss(
        model, cfg.loss_weights, x_tr[perm], y_tr[perm], t_tr[perm], u_tr[perm], v_tr[perm], x_col, y_col, t_col
    )
    assert lowest_ckpt["best_train_loss"] == pytest.approx(eval_metrics["loss_total"], abs=1e-6)


def test_evaluate_checkpoint_uses_checkpoint_architecture_over_yaml(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=12, n_time=4)
    ckpt_dir = tmp_path / "ckpts"

    cfg_ckpt = _make_smoke_config(mat_file, ckpt_dir, epochs_adam=1, use_lbfgs=False)
    ckpt_path = train_pinn(cfg_ckpt)

    # Pass a conflicting YAML-like config with different model & physics settings
    cfg_different = FluidFlowConfig(
        seed=99,
        device="cpu",
        data=cfg_ckpt.data,
        model=ModelConfig(hidden_layers=5, hidden_units=24, activation="gelu"),
        training=cfg_ckpt.training,
    )
    metrics = evaluate_checkpoint(cfg_different, ckpt_path, snapshot_index=2, batch_size=5)
    assert set(metrics.keys()) == {"rel_l2_u", "rel_l2_v", "rel_l2_p_centered"}
    assert (Path(cfg_different.training.results_dir) / "wake_snapshot_2_comparison.png").exists()


def test_evaluate_checkpoint_legacy_without_config(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=12, n_time=4)
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    cfg = _make_smoke_config(mat_file, ckpt_dir, epochs_adam=1, use_lbfgs=False)
    ds = load_cylinder_wake_mat(mat_file)
    lb, ub = ds.bounds
    model = CylinderPINN(lb=lb, ub=ub, hidden_layers=2, hidden_units=8)

    legacy_path = ckpt_dir / "legacy_eval.pt"
    torch.save({"model_state_dict": model.state_dict(), "lb": lb, "ub": ub}, legacy_path)

    metrics = evaluate_checkpoint(cfg, legacy_path, snapshot_index=1, batch_size=6)
    assert all(np.isfinite(v) for v in metrics.values())


def test_evaluate_checkpoint_invalid_args(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=10, n_time=4)
    cfg = _make_smoke_config(mat_file, tmp_path / "ckpts", epochs_adam=1, use_lbfgs=False)
    ckpt_path = train_pinn(cfg)

    with pytest.raises(ValueError, match="batch_size"):
        evaluate_checkpoint(cfg, ckpt_path, snapshot_index=0, batch_size=0)
    with pytest.raises(ValueError, match="snapshot_index"):
        evaluate_checkpoint(cfg, ckpt_path, snapshot_index=-1, batch_size=4)
    with pytest.raises(ValueError, match="snapshot_index"):
        evaluate_checkpoint(cfg, ckpt_path, snapshot_index=4, batch_size=4)


def test_training_sampler_excludes_reserved_snapshots(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=50, n_time=200)
    ds = load_cylinder_wake_mat(mat_file)

    reserved = (0, 50, 100, 150, 199)
    _, _, t_tr, _, _ = sample_training_points(
        ds, 5000, device=torch.device("cpu"), seed=42, excluded_time_indices=reserved
    )
    sampled_times = set(np.round(t_tr.numpy().ravel(), 6).tolist())
    unique_t = np.sort(np.unique(ds.t.ravel()))
    reserved_times = {round(float(unique_t[i]), 6) for i in reserved}

    assert sampled_times.isdisjoint(reserved_times)


def test_training_sampler_raises_if_insufficient_eligible_points(tmp_path: Path) -> None:
    mat_file = tmp_path / "cylinder_nektar_wake.mat"
    _write_synthetic_wake_mat(mat_file, n_spatial=5, n_time=4)
    ds = load_cylinder_wake_mat(mat_file)

    # Excluding snapshot 0 leaves 5 * 3 = 15 eligible points; requesting 16 must fail
    with pytest.raises(ValueError, match="eligible training points"):
        sample_training_points(
            ds, 16, device=torch.device("cpu"), seed=42, excluded_time_indices=(0,)
        )


def test_vorticity_solid_body_rotation_grid_and_pinn() -> None:
    """u = -Omega*y, v = Omega*x => omega_z = 2*Omega everywhere (even with shuffled points)."""
    omega = 1.75
    xs = np.linspace(1.0, 5.0, 15)
    ys = np.linspace(-2.0, 2.0, 11)
    gx, gy = np.meshgrid(xs, ys)
    x_flat = gx.ravel()
    y_flat = gy.ravel()
    # Shuffle point ordering to verify coordinate sorting
    perm = np.random.default_rng(11).permutation(x_flat.size)
    x_shuf, y_shuf = x_flat[perm], y_flat[perm]
    u_shuf = -omega * y_shuf
    v_shuf = omega * x_shuf

    ux, uy, oz_grid = compute_vorticity_from_points(x_shuf, y_shuf, u_shuf, v_shuf)
    assert oz_grid.shape == (len(uy), len(ux))
    assert np.allclose(oz_grid, 2.0 * omega, atol=1e-10)

    class _SolidRotation(torch.nn.Module):
        formulation = "primitive"

        def forward(self, x: torch.Tensor, y: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return torch.cat([-omega * y, omega * x, torch.zeros_like(x)], dim=1)

    xt = torch.tensor(x_shuf[:20], dtype=torch.float64).view(-1, 1).requires_grad_(True)
    yt = torch.tensor(y_shuf[:20], dtype=torch.float64).view(-1, 1).requires_grad_(True)
    tt = torch.zeros_like(xt, requires_grad=True)
    oz_pinn = compute_pinn_vorticity(_SolidRotation(), xt, yt, tt)  # type: ignore[arg-type]
    assert np.allclose(oz_pinn, 2.0 * omega, atol=1e-12)


def test_vorticity_analytical_taylor_green_and_irrotational() -> None:
    """Validate spatially varying Taylor-Green vorticity and zero vorticity for potential flow."""
    xs = np.linspace(0.2, 2.6, 25)
    ys = np.linspace(0.3, 2.5, 25)
    gx, gy = np.meshgrid(xs, ys)
    u = -np.cos(gx.ravel()) * np.sin(gy.ravel())
    v = np.sin(gx.ravel()) * np.cos(gy.ravel())
    expected_oz = 2.0 * np.cos(gx) * np.cos(gy)

    _, _, oz_tg = compute_vorticity_from_points(gx.ravel(), gy.ravel(), u, v)
    # Interior points avoid 2nd-order boundary finite-difference error
    assert np.allclose(oz_tg[1:-1, 1:-1], expected_oz[1:-1, 1:-1], atol=3e-3)

    # Irrotational stagnation flow u = x, v = -y => omega_z = 0
    _, _, oz_pot = compute_vorticity_from_points(gx.ravel(), gy.ravel(), gx.ravel(), -gy.ravel())
    assert np.allclose(oz_pot, 0.0, atol=1e-12)


def test_vorticity_non_cartesian_scattered_points() -> None:
    """Verify vorticity computation falls back cleanly on non-Cartesian scattered points."""
    rng = np.random.default_rng(7)
    x = rng.uniform(1.0, 5.0, size=300)
    y = rng.uniform(-2.0, 2.0, size=300)
    omega = 0.8
    u = -omega * y
    v = omega * x

    _, _, oz_grid = compute_vorticity_from_points(x, y, u, v, grid_nx=20, grid_ny=16)
    valid = np.isfinite(oz_grid)
    assert valid.any()
    assert np.allclose(oz_grid[valid], 2.0 * omega, atol=1e-10)


def test_integration_adapter_success_and_no_torch(tmp_path: Path) -> None:
    """Adapter generates evaluation_summary.json with Module 3 keys without importing torch."""
    import json
    import subprocess
    import sys

    src_json = tmp_path / "fluid_flow_metrics.json"
    out_json = tmp_path / "evaluation_summary.json"
    payload = {
        "module_name": "Module 4: Fluid Flow",
        "model_name": "CylinderPINN",
        "reynolds_number": 100.0,
        "adam_metrics": {
            "relative_l2_u": 0.0651,
            "relative_l2_v": 0.3094,
            "relative_l2_p_centered": 0.3532,
        },
        "lbfgs_metrics": {
            "relative_l2_u": 0.0395,
            "relative_l2_v": 0.1457,
            "relative_l2_p_centered": 0.2499,
        },
    }
    src_json.write_text(json.dumps(payload), encoding="utf-8")

    # Verify integration_adapter.py itself does not import torch in a fresh interpreter
    code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('integration_adapter', r'src/fluid_flow/integration_adapter.py'); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "assert 'torch' not in sys.modules; "
        f"mod.write_evaluation_summary(r'{src_json}', r'{out_json}'); "
        "assert 'torch' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0
    assert out_json.is_file()


def test_integration_adapter_metric_extraction(tmp_path: Path) -> None:
    """Adapter extracts L-BFGS metrics to top-level Module 3 keys and preserves nested sections."""
    import json
    from src.fluid_flow.integration_adapter import build_evaluation_summary

    src_json = tmp_path / "fluid_flow_metrics.json"
    payload = {
        "module_name": "Module 4: Fluid Flow",
        "adam_metrics": {
            "relative_l2_u": 0.11,
            "relative_l2_v": 0.22,
            "relative_l2_p_centered": 0.33,
            "per_snapshot": [{"snapshot": 0, "relative_l2_u": 0.11}],
        },
        "lbfgs_metrics": {
            "relative_l2_u": 0.04,
            "relative_l2_v": 0.08,
            "relative_l2_p_centered": 0.12,
            "per_snapshot": [{"snapshot": 0, "relative_l2_u": 0.04}],
        },
    }
    src_json.write_text(json.dumps(payload), encoding="utf-8")

    summary = build_evaluation_summary(src_json)
    assert summary["module_id"] == "fluid_flow"
    assert summary["rel_l2_u"] == pytest.approx(0.04)
    assert summary["rel_l2_v"] == pytest.approx(0.08)
    assert summary["rel_l2_p_centered"] == pytest.approx(0.12)
    assert summary["adam_metrics"]["relative_l2_u"] == pytest.approx(0.11)
    assert summary["adam_metrics"]["per_snapshot"] == payload["adam_metrics"]["per_snapshot"]
    assert summary["lbfgs_metrics"]["relative_l2_p_centered"] == pytest.approx(0.12)


def test_integration_adapter_missing_file(tmp_path: Path) -> None:
    from src.fluid_flow.integration_adapter import build_evaluation_summary

    with pytest.raises(FileNotFoundError, match="not found"):
        build_evaluation_summary(tmp_path / "missing.json")


def test_integration_adapter_invalid_json(tmp_path: Path) -> None:
    from src.fluid_flow.integration_adapter import build_evaluation_summary

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        build_evaluation_summary(bad_json)


def test_integration_adapter_missing_metric_keys(tmp_path: Path) -> None:
    import json
    from src.fluid_flow.integration_adapter import build_evaluation_summary

    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(
        json.dumps({
            "adam_metrics": {"relative_l2_u": 0.1, "relative_l2_v": 0.2, "relative_l2_p_centered": 0.3},
            "lbfgs_metrics": {"relative_l2_u": 0.05},
        }),
        encoding="utf-8",
    )

    with pytest.raises(KeyError, match="lbfgs_metrics.relative_l2_v"):
        build_evaluation_summary(incomplete)
