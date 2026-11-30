"""Validated configuration schemas for dataset-specific nbNODE entry points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence


def _require_positive(name: str, value: float) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def _require_nonnegative(name: str, value: float) -> None:
    if value < 0:
        raise ValueError(f"{name} must be nonnegative, got {value}")


@dataclass(frozen=True)
class ExperimentConfig:
    """User-editable model, training, and cross-validation values.

    Validation labels and fallback policy are deliberately not configurable;
    they are fixed algorithm contracts in the experiment implementation.
    """

    count_pseudocount: float = 0.5
    biomass_log_mse_eps: float = 1e-12
    simplex_eps: float = 1e-8
    underflow_error_token: str = "underflow"

    phi_initial_value: float = 0.01
    phi_lower_bound: float = 0.001
    phi_upper_bound: float = 0.5

    force_cpu: bool = True
    epochs: int = 1000
    learning_rate: float = 0.01
    cv_folds: int = 3
    cv_parallel_jobs: int = 4

    training_seed: int = 66
    early_stop_patience: int = 30
    early_stop_min_delta: float = 1e-8
    log_every: int = 1
    max_training_attempts: int = 5

    lambda_ridge: float = 1e-3
    bnn_layers: int = 2
    bnn_hidden_dim: Optional[int] = None

    dynamics_loss_weights: Sequence[float] = (1e4, 1e5, 1e6)
    biomass_dynamics_weights: Sequence[float] = (1.0, 10.0, 100.0)
    dynamics_loss_type: str = "dirichlet"
    save_logs: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.save_logs, bool):
            raise ValueError("save_logs must be True or False")
        object.__setattr__(
            self, "dynamics_loss_weights", tuple(self.dynamics_loss_weights)
        )
        object.__setattr__(
            self,
            "biomass_dynamics_weights",
            tuple(self.biomass_dynamics_weights),
        )
        _require_nonnegative("count_pseudocount", self.count_pseudocount)
        _require_positive("biomass_log_mse_eps", self.biomass_log_mse_eps)
        _require_positive("simplex_eps", self.simplex_eps)
        if not self.underflow_error_token:
            raise ValueError("underflow_error_token must not be empty")

        if not (
            0
            < self.phi_lower_bound
            <= self.phi_initial_value
            <= self.phi_upper_bound
        ):
            raise ValueError(
                "Phi bounds must satisfy 0 < lower <= initial <= upper"
            )

        if self.epochs < 1:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        _require_positive("learning_rate", self.learning_rate)
        if self.cv_folds < 2:
            raise ValueError(f"cv_folds must be at least 2, got {self.cv_folds}")
        if self.cv_parallel_jobs < 1:
            raise ValueError(
                "cv_parallel_jobs must be positive, "
                f"got {self.cv_parallel_jobs}"
            )
        if self.early_stop_patience < 1:
            raise ValueError(
                "early_stop_patience must be positive, "
                f"got {self.early_stop_patience}"
            )
        _require_nonnegative("early_stop_min_delta", self.early_stop_min_delta)
        if self.log_every < 1:
            raise ValueError(f"log_every must be positive, got {self.log_every}")
        if self.max_training_attempts < 1:
            raise ValueError(
                "max_training_attempts must be positive, "
                f"got {self.max_training_attempts}"
            )

        _require_nonnegative("lambda_ridge", self.lambda_ridge)
        if self.bnn_layers not in (1, 2):
            raise ValueError(
                f"bnn_layers must be 1 or 2, got {self.bnn_layers}"
            )
        if self.bnn_hidden_dim is not None and self.bnn_hidden_dim < 1:
            raise ValueError(
                "bnn_hidden_dim must be positive when specified, "
                f"got {self.bnn_hidden_dim}"
            )

        if not self.dynamics_loss_weights:
            raise ValueError("dynamics_loss_weights must not be empty")
        if not self.biomass_dynamics_weights:
            raise ValueError("biomass_dynamics_weights must not be empty")
        for value in self.dynamics_loss_weights:
            _require_positive("dynamics_loss_weights entry", value)
        for value in self.biomass_dynamics_weights:
            _require_nonnegative("biomass_dynamics_weights entry", value)
        if self.dynamics_loss_type not in {"dirichlet", "mse"}:
            raise ValueError(
                "dynamics_loss_type must be 'dirichlet' or 'mse', "
                f"got {self.dynamics_loss_type!r}"
            )


@dataclass(frozen=True)
class BootstrapConfig:
    """User-editable parallelism and resampling values."""

    bootstrap_parallel_jobs: int = 64
    bootstrap_count: int = 100
    bootstrap_seed_start: int = 0
    minimum_successful_bootstrap_count: int = 98
    bootstrap_alpha: float = 0.01
    max_sampling_redraws_per_row: int = 10_000

    def __post_init__(self) -> None:
        if self.bootstrap_parallel_jobs < 1:
            raise ValueError(
                "bootstrap_parallel_jobs must be positive, got "
                f"{self.bootstrap_parallel_jobs}"
            )
        if self.bootstrap_count < 1:
            raise ValueError(
                f"bootstrap_count must be positive, got {self.bootstrap_count}"
            )
        if self.bootstrap_seed_start < 0:
            raise ValueError(
                "bootstrap_seed_start must be nonnegative, got "
                f"{self.bootstrap_seed_start}"
            )
        if not (
            2
            <= self.minimum_successful_bootstrap_count
            <= self.bootstrap_count
        ):
            raise ValueError(
                "minimum_successful_bootstrap_count must be between 2 and "
                "bootstrap_count, got "
                f"{self.minimum_successful_bootstrap_count} for "
                f"bootstrap_count={self.bootstrap_count}"
            )
        if not 0 < self.bootstrap_alpha < 1:
            raise ValueError(
                f"bootstrap_alpha must lie in (0, 1), got {self.bootstrap_alpha}"
            )
        if self.max_sampling_redraws_per_row < 1:
            raise ValueError(
                "max_sampling_redraws_per_row must be positive, got "
                f"{self.max_sampling_redraws_per_row}"
            )
