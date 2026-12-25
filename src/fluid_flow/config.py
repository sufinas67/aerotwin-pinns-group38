"""Configuration schema and YAML loader for Module 4 (Fluid Flow PINN)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


@dataclass(frozen=True)
class DataConfig:
    mat_path: str = "data/raw/cylinder_nektar_wake.mat"
    num_train_samples: int = 5000
    num_collocation_samples: int = 5000
    normalize_inputs: bool = True
    reserved_eval_snapshots: tuple[int, ...] = (0, 50, 100, 150, 199)


@dataclass(frozen=True)
class PhysicsConfig:
    reynolds_number: float = 100.0
    lambda1: float = 1.0
    lambda2: float = 0.01
    inverse_problem: bool = False
    formulation: str = "streamfunction"


@dataclass(frozen=True)
class DomainConfig:
    x_min: float = 1.0
    x_max: float = 8.0
    y_min: float = -2.0
    y_max: float = 2.0
    t_min: float = 0.0
    t_max: float = 19.9


@dataclass(frozen=True)
class ModelConfig:
    hidden_layers: int = 8
    hidden_units: int = 32
    activation: str = "tanh"


@dataclass(frozen=True)
class TrainingConfig:
    epochs_adam: int = 5000
    lr_adam: float = 1e-3
    batch_size: int = 2500
    use_lbfgs: bool = True
    lbfgs_max_iter: int = 500
    log_interval: int = 100
    checkpoint_interval: int = 1000
    checkpoint_dir: str = "checkpoints/fluid_flow"
    results_dir: str = "results/fluid_flow"


@dataclass(frozen=True)
class LossWeightsConfig:
    data: float = 1.0
    pde: float = 1.0
    boundary: float = 0.0
    initial: float = 0.0


@dataclass(frozen=True)
class FluidFlowConfig:
    seed: int = 42
    device: str = "auto"
    data: DataConfig = field(default_factory=DataConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    domain: DomainConfig = field(default_factory=DomainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss_weights: LossWeightsConfig = field(default_factory=LossWeightsConfig)

    def resolve_device(self) -> torch.device:
        """Resolve execution device, preferring CUDA when available in auto mode."""
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)


def _merge_section(cls: type, raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    if "reserved_eval_snapshots" in filtered and isinstance(filtered["reserved_eval_snapshots"], list):
        filtered["reserved_eval_snapshots"] = tuple(int(i) for i in filtered["reserved_eval_snapshots"])
    return cls(**filtered)


def load_config(path: str | Path = "configs/fluid_flow.yaml") -> FluidFlowConfig:
    """Load and validate Module 4 configuration from a YAML file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return FluidFlowConfig(
        seed=int(raw.get("seed", 42)),
        device=str(raw.get("device", "auto")),
        data=_merge_section(DataConfig, raw.get("data")),
        physics=_merge_section(PhysicsConfig, raw.get("physics")),
        domain=_merge_section(DomainConfig, raw.get("domain")),
        model=_merge_section(ModelConfig, raw.get("model")),
        training=_merge_section(TrainingConfig, raw.get("training")),
        loss_weights=_merge_section(LossWeightsConfig, raw.get("loss_weights")),
    )
