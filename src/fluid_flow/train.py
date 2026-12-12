"""Training pipeline for Module 4: 2D Flow Past a Cylinder PINN."""

import argparse
from pathlib import Path

import torch
from tqdm import trange

from src.fluid_flow.config import FluidFlowConfig, load_config
from src.fluid_flow.data_loader import load_cylinder_wake_mat
from src.fluid_flow.losses import compute_total_loss
from src.fluid_flow.model import CylinderPINN
from src.fluid_flow.sampler import sample_collocation_points, sample_training_points


def train_pinn(cfg: FluidFlowConfig) -> Path:
    """Train CylinderPINN with Adam followed by optional L-BFGS fine-tuning."""
    torch.manual_seed(cfg.seed)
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
        dataset, cfg.data.num_train_samples, device=device, seed=cfg.seed
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr_adam)
    n_train = x_tr.shape[0]
    batch_size = min(cfg.training.batch_size, n_train)

    model.train()
    pbar = trange(cfg.training.epochs_adam, desc="Adam", leave=True)
    for epoch in pbar:
        perm = torch.randperm(n_train, device=device)[:batch_size]
        x_col, y_col, t_col = sample_collocation_points(
            cfg.domain,
            min(cfg.data.num_collocation_samples, batch_size),
            device=device,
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

        if (epoch + 1) % cfg.training.log_interval == 0 or epoch == 0:
            pbar.set_postfix(
                total=f"{metrics['loss_total']:.3e}",
                pde=f"{metrics['loss_pde']:.3e}",
                data=f"{metrics['loss_data']:.3e}",
            )

    if cfg.training.use_lbfgs:
        x_col, y_col, t_col = sample_collocation_points(
            cfg.domain, batch_size, device=device, seed=cfg.seed + 1
        )
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            max_iter=cfg.training.lbfgs_max_iter,
            history_size=50,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            lbfgs.zero_grad()
            loss_val, _ = compute_total_loss(
                model,
                cfg.loss_weights,
                x_tr[:batch_size],
                y_tr[:batch_size],
                t_tr[:batch_size],
                u_tr[:batch_size],
                v_tr[:batch_size],
                x_col,
                y_col,
                t_col,
            )
            loss_val.backward()
            return loss_val

        lbfgs.step(closure)

    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "pinn_cylinder.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "lb": lb,
            "ub": ub,
            "config": cfg,
        },
        ckpt_path,
    )
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Module 4 Fluid Flow PINN.")
    parser.add_argument("--config", default="configs/fluid_flow.yaml")
    args = parser.parse_args()
    saved = train_pinn(load_config(args.config))
    print(f"Saved checkpoint to: {saved}")
