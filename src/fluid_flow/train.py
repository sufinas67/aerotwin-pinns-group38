"""Training pipeline for Module 4: 2D Flow Past a Cylinder PINN."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import trange

from src.fluid_flow.config import FluidFlowConfig, LossWeightsConfig, load_config
from src.fluid_flow.data_loader import load_cylinder_wake_mat
from src.fluid_flow.losses import compute_data_loss, compute_pde_loss, compute_total_loss
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.sampler import sample_collocation_points, sample_training_points


def _seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (CPU and CUDA) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_states() -> dict[str, object]:
    """Capture Python, NumPy, PyTorch CPU, and CUDA RNG states for checkpointing."""
    states: dict[str, object] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, object] | None) -> None:
    """Restore saved RNG states if present in a checkpoint."""
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])  # type: ignore[arg-type]
    if "numpy" in states:
        np.random.set_state(states["numpy"])  # type: ignore[arg-type]
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu())
    if "torch_cuda" in states and torch.cuda.is_available():
        cuda_states = states["torch_cuda"]
        if isinstance(cuda_states, list):
            torch.cuda.set_rng_state_all([s.cpu() for s in cuda_states])


def _save_checkpoint(
    path: Path,
    model: CylinderPINN,
    lb: np.ndarray,
    ub: np.ndarray,
    cfg: FluidFlowConfig,
    epoch: int,
    best_train_loss: float,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Save model, optimizer, RNG states, epoch, seed, and config metadata."""
    payload: dict[str, object] = {
        "model_state_dict": model.state_dict(),
        "lb": lb,
        "ub": ub,
        "config": cfg,
        "epoch": epoch,
        "best_train_loss": best_train_loss,
        "seed": cfg.seed,
        "rng_states": _capture_rng_states(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def compute_chunked_full_batch_loss(
    model: CylinderPINN,
    weights: LossWeightsConfig,
    x_data: torch.Tensor,
    y_data: torch.Tensor,
    t_data: torch.Tensor,
    u_data: torch.Tensor,
    v_data: torch.Tensor,
    x_col: torch.Tensor,
    y_col: torch.Tensor,
    t_col: torch.Tensor,
    chunk_size: int,
    backward: bool = True,
) -> torch.Tensor:
    """
    Evaluate exact sample-weighted full-dataset loss over memory-bounded chunks.

    Each data chunk of size n_k contributes weights.data * (n_k / N_data) * MSE_k,
    and each collocation chunk of size m_k contributes weights.pde * (m_k / N_col) * PDE_k,
    preserving exact gradient equivalence with the full-batch objective even for uneven chunks.
    """
    n_data = x_data.shape[0]
    n_col = x_col.shape[0]
    step = max(1, chunk_size)
    total_loss = torch.zeros((), dtype=x_data.dtype, device=x_data.device)

    for start in range(0, n_data, step):
        end = min(start + step, n_data)
        weight_d = weights.data * ((end - start) / n_data)
        chunk_d = weight_d * compute_data_loss(
            model,
            x_data[start:end],
            y_data[start:end],
            t_data[start:end],
            u_data[start:end],
            v_data[start:end],
        )
        if backward:
            chunk_d.backward()
        total_loss = total_loss + chunk_d.detach()

    for start in range(0, n_col, step):
        end = min(start + step, n_col)
        weight_p = weights.pde * ((end - start) / n_col)
        chunk_p = weight_p * compute_pde_loss(
            model,
            x_col[start:end],
            y_col[start:end],
            t_col[start:end],
        )
        if backward:
            chunk_p.backward()
        total_loss = total_loss + chunk_p.detach()

    return total_loss


def train_pinn(
    cfg: FluidFlowConfig,
    resume_from: str | Path | None = None,
    lbfgs_only: bool = False,
) -> Path:
    """
    Train CylinderPINN with Adam followed by optional chunked full-dataset L-BFGS fine-tuning.

    Notes:
    - `pinn_cylinder_lowest_train_loss.pt` tracks the lowest mini-batch training loss,
      not a held-out validation or generalization metric.
    - Resuming restores Python, NumPy, CPU, and CUDA RNG states when available, serving
      as a reproducible warm-start (bit-exact CUDA continuation is not guaranteed unless
      `torch.use_deterministic_algorithms(True)` is enabled).
    """
    if lbfgs_only and resume_from is None:
        raise ValueError(
            "lbfgs_only=True requires resume_from (a pre-trained checkpoint path)."
        )

    _seed_everything(cfg.seed)
    device = cfg.resolve_device()

    dataset = load_cylinder_wake_mat(cfg.data.mat_path)
    lb, ub = dataset.bounds

    model = CylinderPINN(
        lb=lb,
        ub=ub,
        hidden_layers=cfg.model.hidden_layers,
        hidden_units=cfg.model.hidden_units,
        activation=cfg.model.activation,
        formulation=cfg.physics.formulation,
        lambda1=cfg.physics.lambda1,
        lambda2=cfg.physics.lambda2,
        inverse_problem=cfg.physics.inverse_problem,
    ).to(device)

    x_tr, y_tr, t_tr, u_tr, v_tr = sample_training_points(
        dataset,
        cfg.data.num_train_samples,
        device=device,
        seed=cfg.seed,
        excluded_time_indices=cfg.data.reserved_eval_snapshots,
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr_adam)
    start_epoch = 0
    best_train_loss = float("inf")

    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_train_loss = float(
            ckpt.get("best_train_loss", ckpt.get("best_loss", float("inf")))
        )
        if not lbfgs_only and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        _restore_rng_states(ckpt.get("rng_states"))

    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    lowest_loss_ckpt_path = ckpt_dir / "pinn_cylinder_lowest_train_loss.pt"

    n_train = x_tr.shape[0]
    batch_size = min(cfg.training.batch_size, n_train)

    model.train()
    if not lbfgs_only and start_epoch < cfg.training.epochs_adam:
        pbar = trange(
            start_epoch, cfg.training.epochs_adam, desc="Adam", leave=True
        )
        for epoch_idx in pbar:
            epoch = epoch_idx + 1
            perm = torch.randperm(n_train, device=device)[:batch_size]
            x_col, y_col, t_col = sample_collocation_points(
                cfg.domain,
                min(cfg.data.num_collocation_samples, batch_size),
                device=device,
                seed=cfg.seed + epoch,
            )

            optimizer.zero_grad(set_to_none=True)
            loss, metrics = compute_total_loss(
                model,
                cfg.loss_weights,
                x_tr[perm],
                y_tr[perm],
                t_tr[perm],
                u_tr[perm],
                v_tr[perm],
                x_col,
                y_col,
                t_col,
            )
            loss.backward()
            optimizer.step()

            # Evaluate loss on post-update weights so saved metrics match the saved checkpoint
            _, post_metrics = compute_total_loss(
                model,
                cfg.loss_weights,
                x_tr[perm],
                y_tr[perm],
                t_tr[perm],
                u_tr[perm],
                v_tr[perm],
                x_col,
                y_col,
                t_col,
            )

            if post_metrics["loss_total"] < best_train_loss:
                best_train_loss = post_metrics["loss_total"]
                _save_checkpoint(
                    lowest_loss_ckpt_path,
                    model,
                    lb,
                    ub,
                    cfg,
                    epoch,
                    best_train_loss,
                    optimizer,
                )

            if (
                cfg.training.checkpoint_interval > 0
                and epoch % cfg.training.checkpoint_interval == 0
            ):
                _save_checkpoint(
                    ckpt_dir / f"pinn_cylinder_epoch_{epoch}.pt",
                    model,
                    lb,
                    ub,
                    cfg,
                    epoch,
                    best_train_loss,
                    optimizer,
                )

            if epoch % cfg.training.log_interval == 0 or epoch == start_epoch + 1:
                pbar.set_postfix(
                    total=f"{metrics['loss_total']:.3e}",
                    pde=f"{metrics['loss_pde']:.3e}",
                    data=f"{metrics['loss_data']:.3e}",
                )

    ran_lbfgs = cfg.training.use_lbfgs or lbfgs_only
    if ran_lbfgs:
        x_col_full, y_col_full, t_col_full = sample_collocation_points(
            cfg.domain,
            cfg.data.num_collocation_samples,
            device=device,
            seed=cfg.seed + 10_000,
        )

        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=cfg.training.lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            return compute_chunked_full_batch_loss(
                model,
                cfg.loss_weights,
                x_tr,
                y_tr,
                t_tr,
                u_tr,
                v_tr,
                x_col_full,
                y_col_full,
                t_col_full,
                chunk_size=cfg.training.batch_size,
                backward=True,
            )

        lbfgs.step(closure)

    final_name = "pinn_cylinder_lbfgs_finetuned.pt" if lbfgs_only else "pinn_cylinder.pt"
    ckpt_path = ckpt_dir / final_name
    _save_checkpoint(
        ckpt_path,
        model,
        lb,
        ub,
        cfg,
        cfg.training.epochs_adam if not lbfgs_only else start_epoch,
        best_train_loss,
        None if ran_lbfgs else optimizer,
    )
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Module 4 Fluid Flow PINN.")
    parser.add_argument("--config", default="configs/fluid_flow.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from.")
    parser.add_argument(
        "--lbfgs-only",
        action="store_true",
        help="Skip Adam and run L-BFGS fine-tuning from --resume checkpoint.",
    )
    args = parser.parse_args()
    if args.lbfgs_only and args.resume is None:
        parser.error("--lbfgs-only requires --resume <checkpoint_path>")
    saved = train_pinn(
        load_config(args.config),
        resume_from=args.resume,
        lbfgs_only=args.lbfgs_only,
    )
    print(f"Saved checkpoint to: {saved}")
