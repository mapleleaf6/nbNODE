"""Shared checkpoint construction and model-state restoration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch

from . import model, training
from .artifacts import require_mapping
from .config_schema import ExperimentConfig


CHECKPOINT_FORMAT_VERSION = 2


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    payload = torch.load(path, map_location=model.device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Checkpoint must contain a dictionary: {path}")
    return payload


def build_model_config(
    data: Any,
    fitted: Any,
    task: Mapping[str, Any],
    config: ExperimentConfig,
    extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the common model metadata saved by source and bootstrap fits."""

    n_taxa = len(data.taxon_names)
    result: Dict[str, Any] = {
        "n_taxa": n_taxa,
        "n_observations": fitted.prepared.initial_relative.shape[0],
        "n_shooting_pairs": fitted.prepared.target_counts_next.shape[0],
        "n_active_latent_logits": int(
            fitted.prepared.observation_mask.sum().item()
        ),
        "n_trainable_latent_logits": int(fitted.trajectory.active_logits.numel()),
        "bnn_input_dim": fitted.model.bnn_input_dim,
        "bnn_input_features": [
            "masked_relative_abundance",
            "masked_finite_difference_relative_abundance",
        ],
        "growth_rate_parameterization": "softplus_positive",
        "interaction_diagonal_parameterization": "negative_softplus",
        "bnn_layers": int(task["bnn_layers"]),
        "bnn_hidden_dim": config.bnn_hidden_dim,
        "bnn_hidden_dim_effective": (
            n_taxa
            if config.bnn_hidden_dim is None
            else int(config.bnn_hidden_dim)
        ),
        "phi_module": "LearnedPhi",
        "biomass_state": "integrated_with_relative_abundance",
        "biomass_explicit_loss": "log_mse",
    }
    if extras:
        overlap = set(result).intersection(extras)
        if overlap:
            raise ValueError(
                f"Model-config extras replace shared keys: {sorted(overlap)}"
            )
        result.update(extras)
    return result


def restore_model(
    checkpoint: Mapping[str, Any],
    task: Mapping[str, Any],
    config: ExperimentConfig,
) -> model.ReplicatorMultinomialModel:
    """Strictly restore the model portion of a checkpoint."""
    model_config = require_mapping(
        checkpoint, "model_config", Path("<checkpoint>")
    )
    n_taxa = int(model_config["n_taxa"])
    if int(task["bnn_layers"]) != int(model_config["bnn_layers"]):
        raise ValueError("Checkpoint BNN layer count differs from the task")
    fitted_model = model.build_model(
        n_taxa=n_taxa,
        seed=config.training_seed,
        bnn_layers=int(task["bnn_layers"]),
    )
    training.attach_learned_phi(
        model=fitted_model,
        initial_value=config.phi_initial_value,
        lower_bound=config.phi_lower_bound,
        upper_bound=config.phi_upper_bound,
    )
    fitted_model.load_state_dict(
        require_mapping(checkpoint, "model_state_dict", Path("<checkpoint>")),
        strict=True,
    )
    fitted_model.eval()
    if not all(
        torch.isfinite(parameter).all().item()
        for parameter in fitted_model.parameters()
    ):
        raise ValueError("Checkpoint model contains nonfinite parameters")
    return fitted_model


def restore_model_and_trajectory(
    checkpoint: Mapping[str, Any],
    data: Any,
    prepared: model.PreparedStudyData,
    task: Mapping[str, Any],
    config: ExperimentConfig,
) -> Tuple[model.ReplicatorMultinomialModel, model.MaskedLatentRelativeTrajectory]:
    """Strictly restore a fitted model and its latent trajectory."""

    saved_n_taxa = int(
        require_mapping(checkpoint, "model_config", Path("<checkpoint>"))[
            "n_taxa"
        ]
    )
    if saved_n_taxa != len(data.taxon_names):
        raise ValueError("Checkpoint taxon dimension differs from loaded data")
    fitted_model = restore_model(checkpoint, task, config)
    trajectory = model.MaskedLatentRelativeTrajectory(
        initial_relative=prepared.initial_relative,
        active_mask=prepared.observation_mask,
    ).to(model.device)
    trajectory.load_state_dict(
        require_mapping(
            checkpoint, "trajectory_state_dict", Path("<checkpoint>")
        ),
        strict=True,
    )
    trajectory.eval()
    if not all(
        torch.isfinite(parameter).all().item()
        for parameter in trajectory.parameters()
    ):
        raise ValueError("Checkpoint trajectory contains nonfinite parameters")
    return fitted_model, trajectory


def learned_phi_from_state(
    checkpoint: Mapping[str, Any],
    config: ExperimentConfig,
) -> float:
    model_state = require_mapping(
        checkpoint, "model_state_dict", Path("<checkpoint>")
    )
    raw_phi = model_state.get("phi_model.raw_phi")
    if not isinstance(raw_phi, torch.Tensor) or raw_phi.numel() != 1:
        raise ValueError("Checkpoint has invalid learned-phi state")
    value = float(
        torch.clamp(
            torch.nn.functional.softplus(raw_phi.detach().cpu()),
            min=config.phi_lower_bound,
            max=config.phi_upper_bound,
        ).item()
    )
    if not np.isfinite(value):
        raise ValueError("Checkpoint learned phi is nonfinite")
    return value


def constrained_A_from_checkpoint(
    checkpoint: Mapping[str, Any],
    config: ExperimentConfig,
) -> np.ndarray:
    """Recover the parameterized interaction matrix without trajectory state."""

    model_config = require_mapping(
        checkpoint, "model_config", Path("<checkpoint>")
    )
    fitted_model = restore_model(
        checkpoint,
        task={"bnn_layers": model_config["bnn_layers"]},
        config=config,
    )
    with torch.no_grad():
        interactions = fitted_model.A.detach().cpu().numpy().astype(float, copy=True)
    if (
        interactions.ndim != 2
        or interactions.shape[0] == 0
        or interactions.shape[0] != interactions.shape[1]
        or not np.all(np.isfinite(interactions))
    ):
        raise ValueError(
            f"Checkpoint produced invalid A shape {interactions.shape}"
        )
    return interactions
