"""Shared nbNODE model, losses, one-step prediction, and validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P
from torchdiffeq import odeint

from .config_schema import ExperimentConfig
from . import training


device = torch.device("cpu")
_experiment_config: Optional[ExperimentConfig] = None


def configure_runtime(
    *,
    runtime_device: torch.device,
    experiment_config: ExperimentConfig,
) -> None:
    """Configure process-local numerical settings before constructing objects."""
    if not isinstance(experiment_config, ExperimentConfig):
        raise TypeError("experiment_config must be an ExperimentConfig instance")
    global device, _experiment_config
    device = torch.device(runtime_device)
    _experiment_config = experiment_config


def get_experiment_config() -> ExperimentConfig:
    """Return the process-local configuration or fail before implicit defaults."""
    if _experiment_config is None:
        raise RuntimeError(
            "nbNODE.model.configure_runtime must be called before model operations"
        )
    return _experiment_config


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_underflow_error(exc: BaseException) -> bool:
    return get_experiment_config().underflow_error_token in str(exc).lower()


def pearson_corr(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=float).reshape(-1)
    second = np.asarray(second, dtype=float).reshape(-1)
    valid = np.isfinite(first) & np.isfinite(second)
    first = first[valid]
    second = second[valid]
    if first.size < 2 or np.std(first) < 1e-12 or np.std(second) < 1e-12:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


@dataclass
class ShootingPairBatch:
    begin_time: torch.Tensor
    end_time: torch.Tensor
    begin_idx: torch.Tensor
    end_idx: torch.Tensor
    active_mask: torch.Tensor


@dataclass
class PreparedStudyData:
    initial_relative: np.ndarray
    observation_mask: torch.Tensor
    target_counts_next: torch.Tensor
    shooting_pairs: ShootingPairBatch


@dataclass
class OneStepPrediction:
    """Intermediate tensors from the canonical one-step calculation path."""

    latent_relative: torch.Tensor
    begin_relative: torch.Tensor
    end_relative: torch.Tensor
    forward_difference: torch.Tensor
    observation_biomass: torch.Tensor
    biomass_begin: torch.Tensor
    biomass_end: torch.Tensor
    predicted_augmented: torch.Tensor
    predicted_relative: torch.Tensor
    predicted_biomass_end: torch.Tensor


class MaskedLatentRelativeTrajectory(nn.Module):
    """Train logits only for taxa that are active in each observation."""

    def __init__(self, initial_relative: np.ndarray, active_mask: torch.Tensor):
        super().__init__()
        initial_relative = np.asarray(initial_relative, dtype=np.float32)
        active_mask_np = active_mask.detach().cpu().numpy().astype(bool)
        if initial_relative.shape != active_mask_np.shape:
            raise ValueError("Initial relative abundance and mask shapes do not match")
        active_values = initial_relative[active_mask_np]
        if np.any(active_values <= 0) or not np.isfinite(active_values).all():
            raise ValueError("All active initial relative abundances must be positive")
        if np.any(initial_relative[~active_mask_np] != 0):
            raise ValueError("Inactive initial relative abundances must equal zero")

        self.register_buffer("active_mask", active_mask.to(device), persistent=False)
        self.active_logits = nn.Parameter(
            torch.log(torch.tensor(active_values, dtype=torch.float32, device=device))
        )

    def forward(self) -> torch.Tensor:
        masked_logits = torch.full(
            self.active_mask.shape,
            -torch.inf,
            dtype=self.active_logits.dtype,
            device=self.active_logits.device,
        )
        masked_logits = masked_logits.masked_scatter(
            self.active_mask, self.active_logits
        )
        return torch.softmax(masked_logits, dim=-1)


def normalize_masked_composition(
    values: torch.Tensor,
    active_mask: torch.Tensor,
    eps: Optional[float] = None,
) -> torch.Tensor:
    if values.shape != active_mask.shape:
        raise ValueError(
            f"Values and mask shapes differ: {tuple(values.shape)} and "
            f"{tuple(active_mask.shape)}"
        )
    effective_eps = (
        get_experiment_config().simplex_eps if eps is None else float(eps)
    )
    active_values = torch.where(
        active_mask,
        torch.clamp(values, min=effective_eps),
        torch.zeros_like(values),
    )
    denominator = active_values.sum(dim=-1, keepdim=True)
    if bool(torch.any(denominator <= 0).item()):
        raise ValueError("Masked composition has no positive active mass")
    return active_values / denominator


def masked_mse_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape != active_mask.shape:
        raise ValueError("Prediction, target, and mask shapes must match")
    active_error = ((prediction - target) ** 2)[active_mask]
    return active_error.mean()


def masked_dirichlet_dynamics_nll(
    latent_next: torch.Tensor,
    predicted_next: torch.Tensor,
    active_mask: torch.Tensor,
    concentration: float,
) -> torch.Tensor:
    if latent_next.shape != predicted_next.shape or latent_next.shape != active_mask.shape:
        raise ValueError("Dirichlet inputs and mask must have identical shapes")
    if concentration <= 0:
        raise ValueError(f"Dirichlet concentration must be positive, got {concentration}")

    alpha = concentration * predicted_next
    safe_alpha = torch.where(active_mask, alpha, torch.ones_like(alpha))
    log_latent = torch.where(
        active_mask,
        torch.log(latent_next.clamp_min(get_experiment_config().simplex_eps)),
        torch.zeros_like(latent_next),
    )
    alpha_sum = torch.sum(torch.where(active_mask, alpha, 0.0), dim=-1)
    log_probability = (
        torch.lgamma(alpha_sum)
        - torch.sum(torch.lgamma(safe_alpha), dim=-1)
        + torch.sum(
            torch.where(
                active_mask,
                (alpha - 1.0) * log_latent,
                torch.zeros_like(alpha),
            ),
            dim=-1,
        )
    )
    nll = -log_probability
    richness = active_mask.sum(dim=-1).to(dtype=nll.dtype)
    return torch.mean(nll / richness)


def offdiag_l2(interactions: torch.Tensor) -> torch.Tensor:
    dimension = interactions.shape[0]
    active = ~torch.eye(dimension, dtype=torch.bool, device=interactions.device)
    if not bool(torch.any(active).item()):
        return torch.tensor(0.0, dtype=interactions.dtype, device=interactions.device)
    return torch.mean(interactions[active] ** 2)


class AConstraint(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        diagonal_raw = torch.diag(values)
        diagonal_new = -F.softplus(diagonal_raw)
        return values - torch.diag(diagonal_raw) + torch.diag(diagonal_new)


class SoftplusPos(nn.Module):
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return F.softplus(values)


def build_bnn(input_dim: int, n_taxa: int, bnn_layers: int) -> nn.Sequential:
    if bnn_layers == 1:
        return nn.Sequential(nn.Linear(input_dim, 1), nn.Softplus())
    if bnn_layers == 2:
        configured_hidden_dim = get_experiment_config().bnn_hidden_dim
        hidden_dim = (
            n_taxa
            if configured_hidden_dim is None
            else int(configured_hidden_dim)
        )
        return nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
            nn.Softplus(),
        )
    raise ValueError(f"bnn_layers must be 1 or 2, got {bnn_layers}")


class ReplicatorMultinomialModel(nn.Module):
    def __init__(
        self,
        interaction_init: np.ndarray,
        growth_init: np.ndarray,
        bnn_layers: int,
    ) -> None:
        super().__init__()
        self.bnn_layers = int(bnn_layers)
        self.A = nn.Parameter(
            torch.tensor(interaction_init, dtype=torch.float32, device=device)
        )
        self.r = nn.Parameter(
            torch.tensor(growth_init, dtype=torch.float32, device=device)
        )
        P.register_parametrization(self, "A", AConstraint())
        P.register_parametrization(self, "r", SoftplusPos())

        self.n_taxa = len(growth_init)
        self.bnn_input_dim = 2 * self.n_taxa
        self.BNN = build_bnn(
            input_dim=self.bnn_input_dim,
            n_taxa=self.n_taxa,
            bnn_layers=self.bnn_layers,
        )

    def predict_biomass(
        self,
        relative: torch.Tensor,
        finite_difference: torch.Tensor,
    ) -> torch.Tensor:
        if relative.shape != finite_difference.shape:
            raise ValueError("BNN relative abundance and difference shapes must match")
        return self.BNN(torch.cat([relative, finite_difference], dim=-1))

    def fitness(self, relative: torch.Tensor, biomass: torch.Tensor) -> torch.Tensor:
        return (relative @ self.A.T) * biomass + self.r

    def augmented_dynamics(self, state: torch.Tensor) -> torch.Tensor:
        relative = state[:, : self.n_taxa]
        biomass = state[:, self.n_taxa :]
        fitness = self.fitness(relative=relative, biomass=biomass)
        average_fitness = torch.sum(relative * fitness, dim=-1, keepdim=True)
        relative_derivative = relative * (fitness - average_fitness)
        biomass_derivative = biomass * average_fitness
        return torch.cat([relative_derivative, biomass_derivative], dim=-1)


class PairwiseAugmentedDynamics(nn.Module):
    def __init__(
        self,
        model: ReplicatorMultinomialModel,
        shooting_pairs: ShootingPairBatch,
    ) -> None:
        super().__init__()
        self.model = model
        self.register_buffer(
            "pair_duration",
            shooting_pairs.end_time - shooting_pairs.begin_time,
        )

    def forward(self, _local_time: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.pair_duration.unsqueeze(-1) * self.model.augmented_dynamics(state)


def extract_shoot_from_latent_relative(
    latent_relative: torch.Tensor,
    shooting_pairs: ShootingPairBatch,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        latent_relative[shooting_pairs.begin_idx],
        latent_relative[shooting_pairs.end_idx],
    )


def finite_difference_at_pair_begins(
    forward_difference: torch.Tensor,
    shooting_pairs: ShootingPairBatch,
) -> torch.Tensor:
    previous_difference = torch.cat(
        [forward_difference[:1], forward_difference[:-1]], dim=0
    )
    has_previous_pair = torch.cat(
        [
            torch.zeros(1, dtype=torch.bool, device=forward_difference.device),
            shooting_pairs.end_idx[:-1].eq(shooting_pairs.begin_idx[1:]),
        ],
        dim=0,
    )
    return torch.where(
        has_previous_pair.unsqueeze(-1), previous_difference, forward_difference
    )


def finite_difference_at_observations(
    latent_relative: torch.Tensor,
    forward_difference: torch.Tensor,
    shooting_pairs: ShootingPairBatch,
) -> torch.Tensor:
    begin_difference = finite_difference_at_pair_begins(
        forward_difference=forward_difference,
        shooting_pairs=shooting_pairs,
    )
    observation_difference = torch.zeros_like(latent_relative)
    observation_difference = observation_difference.index_copy(
        0, shooting_pairs.end_idx, forward_difference
    )
    observation_difference = observation_difference.index_copy(
        0, shooting_pairs.begin_idx, begin_difference
    )
    covered = torch.zeros(
        latent_relative.shape[0], dtype=torch.bool, device=latent_relative.device
    )
    covered[shooting_pairs.begin_idx] = True
    covered[shooting_pairs.end_idx] = True
    if not bool(torch.all(covered).item()):
        raise RuntimeError("Every observation must belong to a shooting pair")
    return observation_difference


def bnn_biomass_at_observations(
    model: ReplicatorMultinomialModel,
    latent_relative: torch.Tensor,
    forward_difference: torch.Tensor,
    shooting_pairs: ShootingPairBatch,
) -> torch.Tensor:
    observation_difference = finite_difference_at_observations(
        latent_relative=latent_relative,
        forward_difference=forward_difference,
        shooting_pairs=shooting_pairs,
    )
    return model.predict_biomass(latent_relative, observation_difference).squeeze(-1)


def integrate_one_step_pairs(
    pairwise_dynamics: PairwiseAugmentedDynamics,
    begin_shoot: torch.Tensor,
) -> torch.Tensor:
    local_time = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)
    return odeint(pairwise_dynamics, begin_shoot, local_time)[-1]


def one_step_forward(
    model: ReplicatorMultinomialModel,
    latent_relative: torch.Tensor,
    shooting_pairs: ShootingPairBatch,
) -> OneStepPrediction:
    """Run the canonical one-step path used by loss, validation, and bootstrap."""
    begin_relative, end_relative = extract_shoot_from_latent_relative(
        latent_relative, shooting_pairs
    )
    duration = shooting_pairs.end_time - shooting_pairs.begin_time
    forward_difference = (end_relative - begin_relative) / duration.unsqueeze(-1)
    observation_biomass = bnn_biomass_at_observations(
        model, latent_relative, forward_difference, shooting_pairs
    )
    biomass_begin = observation_biomass[shooting_pairs.begin_idx].unsqueeze(-1)
    biomass_end = observation_biomass[shooting_pairs.end_idx].unsqueeze(-1)
    begin_shoot = torch.cat([begin_relative, biomass_begin], dim=-1)
    predicted_augmented = integrate_one_step_pairs(
        PairwiseAugmentedDynamics(model, shooting_pairs), begin_shoot
    )
    predicted_relative = normalize_masked_composition(
        predicted_augmented[:, : model.n_taxa],
        shooting_pairs.active_mask,
    )
    predicted_biomass_end = predicted_augmented[:, model.n_taxa :]
    return OneStepPrediction(
        latent_relative=latent_relative,
        begin_relative=begin_relative,
        end_relative=end_relative,
        forward_difference=forward_difference,
        observation_biomass=observation_biomass,
        biomass_begin=biomass_begin,
        biomass_end=biomass_end,
        predicted_augmented=predicted_augmented,
        predicted_relative=predicted_relative,
        predicted_biomass_end=predicted_biomass_end,
    )


def compute_biomass_dynamics_loss(
    predicted_end: torch.Tensor,
    target_end: torch.Tensor,
) -> torch.Tensor:
    if predicted_end.shape != target_end.shape:
        raise ValueError("Predicted and target biomass shapes must match")
    biomass_log_mse_eps = get_experiment_config().biomass_log_mse_eps
    predicted_log = torch.log(predicted_end.clamp_min(biomass_log_mse_eps))
    target_log = torch.log(target_end.clamp_min(biomass_log_mse_eps))
    return F.mse_loss(predicted_log, target_log, reduction="mean")


def build_model(
    n_taxa: int,
    seed: int,
    bnn_layers: int,
) -> ReplicatorMultinomialModel:
    set_seed(seed)
    interaction_init = np.random.normal(
        loc=0.0, scale=0.1, size=(n_taxa, n_taxa)
    ).astype(np.float32)
    growth_init = np.random.uniform(low=0.0, high=1.0, size=n_taxa).astype(
        np.float32
    )
    return ReplicatorMultinomialModel(
        interaction_init=interaction_init,
        growth_init=growth_init,
        bnn_layers=bnn_layers,
    ).to(device)


def evaluate_biomass_correlations(
    model: ReplicatorMultinomialModel,
    latent_relative: torch.Tensor,
    shooting_pairs: ShootingPairBatch,
    biomass_references: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Evaluate explicit reference arrays aligned with the latent observations."""

    begin_relative, end_relative = extract_shoot_from_latent_relative(
        latent_relative=latent_relative,
        shooting_pairs=shooting_pairs,
    )
    duration = shooting_pairs.end_time - shooting_pairs.begin_time
    forward_difference = (end_relative - begin_relative) / duration.unsqueeze(-1)
    with torch.no_grad():
        predicted_biomass = bnn_biomass_at_observations(
            model=model,
            latent_relative=latent_relative,
            forward_difference=forward_difference,
            shooting_pairs=shooting_pairs,
        ).cpu().numpy()
    return {
        f"biomass_corr_{column}": pearson_corr(reference, predicted_biomass)
        for column, reference in biomass_references.items()
    }


def compute_loss_components(
    model: ReplicatorMultinomialModel,
    trajectory: MaskedLatentRelativeTrajectory,
    prepared: PreparedStudyData,
    task: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    """Calculate every differentiable training loss component."""
    step = one_step_forward(
        model=model,
        latent_relative=trajectory(),
        shooting_pairs=prepared.shooting_pairs,
    )
    biomass_dynamics_loss = compute_biomass_dynamics_loss(
        step.predicted_biomass_end,
        step.biomass_end,
    )
    if task["dynamics_loss_type"] == "mse":
        dynamics_loss = masked_mse_loss(
            step.predicted_relative,
            step.end_relative,
            prepared.shooting_pairs.active_mask,
        )
        effective_dynamics_loss = task["dynamics_loss_weight"] * dynamics_loss
    elif task["dynamics_loss_type"] == "dirichlet":
        dynamics_loss = masked_dirichlet_dynamics_nll(
            step.end_relative,
            step.predicted_relative,
            prepared.shooting_pairs.active_mask,
            task["dynamics_loss_weight"],
        )
        effective_dynamics_loss = dynamics_loss
    else:
        raise ValueError(f"Unknown dynamics loss: {task['dynamics_loss_type']!r}")

    negbin_loss = training.masked_negbin_nll_from_relative(
        relative_prediction=step.predicted_relative,
        counts=prepared.target_counts_next,
        active_mask=prepared.shooting_pairs.active_mask,
        reduction="mean",
        phi=training.learned_phi(model),
    )
    regularization_loss = task["lambda_ridge"] * offdiag_l2(model.A)
    total_loss = (
        effective_dynamics_loss
        + negbin_loss
        + regularization_loss
        + task["biomass_dynamics_weight"] * biomass_dynamics_loss
    )
    return {
        "total_loss": total_loss,
        "dynamics_loss": dynamics_loss,
        "negbin_loss": negbin_loss,
        "regularization_loss": regularization_loss,
        "biomass_dynamics_loss": biomass_dynamics_loss,
        "latent_relative": step.latent_relative,
        "predicted_relative": step.predicted_relative,
    }


def evaluate_validation_nb_loss(
    model: ReplicatorMultinomialModel,
    prepared: PreparedStudyData,
) -> Dict[str, Any]:
    """Calculate held-out conditional-reconstruction NB loss."""
    observed_relative = torch.tensor(
        prepared.initial_relative,
        dtype=torch.float32,
        device=device,
    )
    with torch.no_grad():
        step = one_step_forward(
            model=model,
            latent_relative=observed_relative,
            shooting_pairs=prepared.shooting_pairs,
        )
        nb_loss_sum = training.masked_negbin_nll_from_relative(
            relative_prediction=step.predicted_relative,
            counts=prepared.target_counts_next,
            active_mask=prepared.shooting_pairs.active_mask,
            reduction="sum",
            phi=training.learned_phi(model),
        )
    n_elements = int(prepared.shooting_pairs.active_mask.sum().item())
    if n_elements <= 0:
        raise RuntimeError("Validation fold contains no active count elements")
    nb_nll = float(nb_loss_sum.item()) / n_elements
    if not np.isfinite(nb_nll):
        raise FloatingPointError("Validation fold produced non-finite NB NLL")
    return {
        "n_pairs": int(prepared.target_counts_next.shape[0]),
        "n_active_elements": n_elements,
        "nb_nll": nb_nll,
    }
