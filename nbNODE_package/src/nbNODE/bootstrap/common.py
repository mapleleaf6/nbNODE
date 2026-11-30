"""Dataset-neutral contracts and persistence for the nbNODE bootstrap."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch

from .. import artifacts
from .. import checkpoint as core_checkpoint
from .. import data as core_data
from .. import experiment as core_experiment
from .. import training as core_training


# These policies are part of the persisted bootstrap contract. They are not
# experiment knobs and therefore deliberately do not live in dataset configs.
SOURCE_CV_VALIDATION_METRIC = core_experiment.VALIDATION_METRIC
SOURCE_CV_VALIDATION_PAIR_POLICY = core_experiment.VALIDATION_PAIR_POLICY
SOURCE_CV_FALLBACK_HYPERPARAMETERS = core_experiment.FALLBACK_HYPERPARAMETERS
BOOTSTRAP_HYPERPARAMETER_POLICY = "reused_from_source_cv_checkpoint"

BOOTSTRAP_MODE = "shoot"
BOOTSTRAP_DIR_NAME = "bootstrap"
# Retained for project-local consumers; shared CI paths omit this directory.
CI_DIR_NAME = "ci"
CHECKPOINT_FILENAME_DEFAULT = "checkpoint.pt"
COUNTS_FILENAME = "counts.npz"
COUNTS_FORMAT_VERSION = 6
CI_FORMAT_VERSION = 7
POST_ESTIMATION_CI_FORMAT_VERSION = 8

INITIAL_CONDITION_POLICY = "retain_observed_time_zero_counts"
ENDPOINT_SAMPLING_POLICY = (
    "sample_every_nonzero_time_shoot_endpoint_with_independent_NB2_counts"
)
ZERO_DEPTH_REDRAW_POLICY = "redraw_endpoint_row_until_active_depth_is_positive"

RAW_A_REPRESENTATION = "raw_A"
POST_ESTIMATION_TRANSFORMATION = "post_estimation_transformation"
A_REPRESENTATION_VALUES = (RAW_A_REPRESENTATION, POST_ESTIMATION_TRANSFORMATION)


class BootstrapAdapter(Protocol):
    """Dataset and output boundary required by the shared bootstrap."""

    config: Any
    bootstrap_config: Any
    experiment_name: str
    checkpoint_root: Path  # Common ancestor of this adapter's result directories.
    log_root: Path
    checkpoint_filename: str
    checkpoint_format_version: int
    dataset_keys: Sequence[str]

    def validate_contract(self) -> None: ...

    def load_study_data_for_key(self, dataset_key: str) -> Any: ...

    def outer_task_fields(self, dataset_key: str) -> Mapping[str, Any]: ...

    def result_variant_dir(
        self, dataset_key: str, dynamics_loss_type: str
    ) -> Path: ...

    def dataset_label(self, dataset_key: str) -> str: ...

    def checkpoint_training_extras(
        self, task: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    def model_config_extras(
        self, data: Any, fitted: Any
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class BootstrapSettings:
    training_seed: int
    epochs: int
    learning_rate: float
    count_pseudocount: float
    cv_folds: int
    cv_parallel_jobs: int
    dynamics_loss_weights: Tuple[float, ...]
    biomass_dynamics_weights: Tuple[float, ...]
    phi_initial_value: float
    phi_lower_bound: float
    phi_upper_bound: float
    bnn_hidden_dim: Optional[int]
    max_training_attempts: int
    bootstrap_count: int
    minimum_successful_bootstrap_count: int
    bootstrap_seed_start: int
    alpha: float
    max_sampling_redraws_per_row: int

    @classmethod
    def from_configs(
        cls, experiment_config: Any, bootstrap_config: Any
    ) -> "BootstrapSettings":
        hidden_dim = experiment_config.bnn_hidden_dim
        return cls(
            training_seed=int(experiment_config.training_seed),
            epochs=int(experiment_config.epochs),
            learning_rate=float(experiment_config.learning_rate),
            count_pseudocount=float(experiment_config.count_pseudocount),
            cv_folds=int(experiment_config.cv_folds),
            cv_parallel_jobs=int(experiment_config.cv_parallel_jobs),
            dynamics_loss_weights=tuple(
                float(value) for value in experiment_config.dynamics_loss_weights
            ),
            biomass_dynamics_weights=tuple(
                float(value) for value in experiment_config.biomass_dynamics_weights
            ),
            phi_initial_value=float(experiment_config.phi_initial_value),
            phi_lower_bound=float(experiment_config.phi_lower_bound),
            phi_upper_bound=float(experiment_config.phi_upper_bound),
            bnn_hidden_dim=None if hidden_dim is None else int(hidden_dim),
            max_training_attempts=int(experiment_config.max_training_attempts),
            bootstrap_count=int(bootstrap_config.bootstrap_count),
            minimum_successful_bootstrap_count=int(
                bootstrap_config.minimum_successful_bootstrap_count
            ),
            bootstrap_seed_start=int(bootstrap_config.bootstrap_seed_start),
            alpha=float(bootstrap_config.bootstrap_alpha),
            max_sampling_redraws_per_row=int(
                bootstrap_config.max_sampling_redraws_per_row
            ),
        )


@dataclass(frozen=True)
class BootstrapContext:
    adapter: BootstrapAdapter
    settings: BootstrapSettings

    @classmethod
    def from_adapter(cls, adapter: BootstrapAdapter) -> "BootstrapContext":
        return cls(
            adapter=adapter,
            settings=BootstrapSettings.from_configs(
                adapter.config, adapter.bootstrap_config
            ),
        )

    @property
    def source_experiment_name(self) -> str:
        return str(self.adapter.experiment_name)

    @property
    def bootstrap_experiment_name(self) -> str:
        return f"{self.source_experiment_name}_bootstrap"

    @property
    def maximum_failed_bootstrap_count(self) -> int:
        return (
            self.settings.bootstrap_count
            - self.settings.minimum_successful_bootstrap_count
        )

    def bootstrap_seeds(self) -> range:
        return range(
            self.settings.bootstrap_seed_start,
            self.settings.bootstrap_seed_start + self.settings.bootstrap_count,
        )

    def candidate_hyperparameters(self) -> List[Dict[str, float]]:
        return [
            {
                "dynamics_loss_weight": dynamics_weight,
                "biomass_dynamics_weight": biomass_weight,
            }
            for dynamics_weight in self.settings.dynamics_loss_weights
            for biomass_weight in self.settings.biomass_dynamics_weights
        ]


@dataclass(frozen=True)
class SourceConfig:
    dataset_key: str
    lambda_ridge: float
    dynamics_loss_type: str
    bnn_layers: int

    def as_outer_task(self, adapter: BootstrapAdapter) -> Dict[str, Any]:
        return {
            "dataset_key": self.dataset_key,
            **dict(adapter.outer_task_fields(self.dataset_key)),
            "lambda_ridge": self.lambda_ridge,
            "dynamics_loss_type": self.dynamics_loss_type,
            "bnn_layers": self.bnn_layers,
        }

    def as_training_task(
        self,
        adapter: BootstrapAdapter,
        selected_hyperparameters: Mapping[str, float],
    ) -> Dict[str, Any]:
        return {
            **self.as_outer_task(adapter),
            "dynamics_loss_weight": float(
                selected_hyperparameters["dynamics_loss_weight"]
            ),
            "biomass_dynamics_weight": float(
                selected_hyperparameters["biomass_dynamics_weight"]
            ),
        }


@dataclass(frozen=True)
class BootstrapTask:
    config: SourceConfig
    bootstrap_seed: int


def build_source_configs(context: BootstrapContext) -> List[SourceConfig]:
    adapter = context.adapter
    configs = [
        SourceConfig(
            dataset_key=str(dataset_key),
            lambda_ridge=float(adapter.config.lambda_ridge),
            dynamics_loss_type=str(adapter.config.dynamics_loss_type),
            bnn_layers=int(adapter.config.bnn_layers),
        )
        for dataset_key in adapter.dataset_keys
    ]
    if not configs or len(configs) != len(set(configs)):
        raise RuntimeError("Bootstrap source configurations are empty or duplicated")
    dataset_keys = tuple(str(value) for value in adapter.dataset_keys)
    if len(dataset_keys) != len(set(dataset_keys)):
        raise RuntimeError("Bootstrap dataset keys are duplicated")
    for config in configs:
        if config.dataset_key not in dataset_keys:
            raise ValueError(f"Unknown bootstrap dataset key: {config.dataset_key!r}")
        if config.dynamics_loss_type != "dirichlet":
            raise ValueError("Learned-phi nbNODE bootstrap requires dirichlet loss")
        if config.lambda_ridge < 0.0 or config.bnn_layers not in {1, 2}:
            raise ValueError("Bootstrap model settings are invalid")
    return configs


def build_bootstrap_tasks(context: BootstrapContext) -> List[BootstrapTask]:
    return [
        BootstrapTask(config=config, bootstrap_seed=bootstrap_seed)
        for config in build_source_configs(context)
        for bootstrap_seed in context.bootstrap_seeds()
    ]


def config_label(context: BootstrapContext, config: SourceConfig) -> str:
    return (
        f"{context.adapter.dataset_label(config.dataset_key)}, "
        f"loss={config.dynamics_loss_type}, lambda={config.lambda_ridge:g}, "
        f"layers={config.bnn_layers}"
    )


def source_model_dir(context: BootstrapContext, config: SourceConfig) -> Path:
    return Path(
        context.adapter.result_variant_dir(
            config.dataset_key, config.dynamics_loss_type
        )
    )


def source_checkpoint_path(
    context: BootstrapContext, config: SourceConfig
) -> Path:
    filename = str(context.adapter.checkpoint_filename)
    if not filename:
        filename = CHECKPOINT_FILENAME_DEFAULT
    return source_model_dir(context, config) / filename


def validate_bootstrap_seed(context: BootstrapContext, bootstrap_seed: int) -> None:
    if bootstrap_seed not in context.bootstrap_seeds():
        raise ValueError(
            "Bootstrap seed must be in "
            f"[{context.settings.bootstrap_seed_start}, "
            f"{context.settings.bootstrap_seed_start + context.settings.bootstrap_count - 1}], "
            f"got {bootstrap_seed}"
        )


def bootstrap_seed_dir(
    context: BootstrapContext, config: SourceConfig, bootstrap_seed: int
) -> Path:
    validate_bootstrap_seed(context, bootstrap_seed)
    return (
        source_model_dir(context, config)
        / BOOTSTRAP_DIR_NAME
        / f"seed_{bootstrap_seed}"
    )


def bootstrap_counts_path(
    context: BootstrapContext, config: SourceConfig, bootstrap_seed: int
) -> Path:
    return bootstrap_seed_dir(context, config, bootstrap_seed) / COUNTS_FILENAME


def bootstrap_checkpoint_path(
    context: BootstrapContext, config: SourceConfig, bootstrap_seed: int
) -> Path:
    return (
        bootstrap_seed_dir(context, config, bootstrap_seed)
        / context.adapter.checkpoint_filename
    )


def bootstrap_log_dir(
    context: BootstrapContext, config: SourceConfig, bootstrap_seed: int
) -> Path:
    return (
        core_experiment.task_log_dir(
            context.adapter, config.dataset_key, config.dynamics_loss_type
        )
        / BOOTSTRAP_DIR_NAME
        / f"seed_{bootstrap_seed}"
    )


def validate_a_representation(a_representation: str) -> None:
    if a_representation not in A_REPRESENTATION_VALUES:
        raise ValueError(
            f"Unknown A representation {a_representation!r}; expected "
            f"{list(A_REPRESENTATION_VALUES)}"
        )


def ci_format_version(a_representation: str) -> int:
    """Return descriptive format metadata for newly saved CI artifacts."""
    validate_a_representation(a_representation)
    if a_representation == POST_ESTIMATION_TRANSFORMATION:
        return POST_ESTIMATION_CI_FORMAT_VERSION
    return CI_FORMAT_VERSION


def ci_output_dir(
    context: BootstrapContext,
    config: SourceConfig,
    a_representation: str,
) -> Path:
    validate_a_representation(a_representation)
    return (
        source_model_dir(context, config)
        / BOOTSTRAP_DIR_NAME
        / a_representation
    )


def ci_output_path(
    context: BootstrapContext,
    config: SourceConfig,
    a_representation: str,
) -> Path:
    alpha_token = core_experiment.float_to_path_token(context.settings.alpha)
    return ci_output_dir(context, config, a_representation) / (
        f"ci_alpha_{alpha_token}.npz"
    )


def significance_output_path(
    context: BootstrapContext,
    config: SourceConfig,
    a_representation: str,
) -> Path:
    alpha_token = core_experiment.float_to_path_token(context.settings.alpha)
    return ci_output_dir(context, config, a_representation) / (
        f"significance_alpha_{alpha_token}.csv"
    )


def validate_runtime_contract(context: BootstrapContext) -> None:
    settings = context.settings
    if not 2 <= settings.minimum_successful_bootstrap_count <= settings.bootstrap_count:
        raise RuntimeError("Invalid bootstrap success threshold")
    context.adapter.validate_contract()
    core_experiment.configure_worker(context.adapter.config)
    torch.set_num_threads(1)
    if context.source_experiment_name != "nbNODE":
        raise RuntimeError("The shared real-data experiment must be named 'nbNODE'")
    if (
        context.adapter.checkpoint_format_version
        != core_checkpoint.CHECKPOINT_FORMAT_VERSION
    ):
        raise RuntimeError("The nbNODE checkpoint contract must remain version 2")
    if SOURCE_CV_FALLBACK_HYPERPARAMETERS not in context.candidate_hyperparameters():
        raise RuntimeError("Fixed CV fallback is outside the configured candidate grid")
    build_source_configs(context)


@dataclass
class SourceBundle:
    config: SourceConfig
    data: Any
    prepared: Any
    checkpoint: Dict[str, Any]
    checkpoint_path: Path
    checkpoint_sha256: str
    selected_dynamics_loss_weight: float
    selected_biomass_dynamics_weight: float
    selection_status: str
    best_validation_nb_nll: Optional[float]
    sampling_phi: float
    model: Any
    trajectory: Any

    def selected_hyperparameters(self) -> Dict[str, float]:
        return {
            "dynamics_loss_weight": self.selected_dynamics_loss_weight,
            "biomass_dynamics_weight": self.selected_biomass_dynamics_weight,
        }

    def as_training_task(self, adapter: BootstrapAdapter) -> Dict[str, Any]:
        return self.config.as_training_task(
            adapter, self.selected_hyperparameters()
        )


def _validate_model_config(
    context: BootstrapContext,
    model_config: Mapping[str, Any],
    checkpoint_path: Path,
    prepared: Any,
    config: SourceConfig,
) -> None:
    n_taxa = prepared.initial_relative.shape[1]
    expected = {
        "n_taxa": n_taxa,
        "n_observations": prepared.initial_relative.shape[0],
        "n_shooting_pairs": prepared.target_counts_next.shape[0],
        "n_active_latent_logits": int(prepared.observation_mask.sum().item()),
        "bnn_input_dim": 2 * n_taxa,
        "bnn_input_features": [
            "masked_relative_abundance",
            "masked_finite_difference_relative_abundance",
        ],
        "growth_rate_parameterization": "softplus_positive",
        "interaction_diagonal_parameterization": "negative_softplus",
        "bnn_layers": config.bnn_layers,
        "bnn_hidden_dim": context.settings.bnn_hidden_dim,
        "bnn_hidden_dim_effective": (
            n_taxa
            if context.settings.bnn_hidden_dim is None
            else context.settings.bnn_hidden_dim
        ),
        "phi_module": "LearnedPhi",
        "biomass_state": "integrated_with_relative_abundance",
        "biomass_explicit_loss": "log_mse",
    }
    for key, value in expected.items():
        artifacts.require_metadata_value(
            model_config, key, value, checkpoint_path, "model_config"
        )
    if "n_trainable_latent_logits" in model_config:
        artifacts.require_metadata_value(
            model_config,
            "n_trainable_latent_logits",
            expected["n_active_latent_logits"],
            checkpoint_path,
            "model_config",
        )


def _validate_data_reference(
    data_reference: Mapping[str, Any], checkpoint_path: Path, data: Any
) -> None:
    artifacts.require_metadata_value(
        data_reference, "taxon_names", data.taxon_names, checkpoint_path, "data_reference"
    )
    artifacts.require_metadata_value(
        data_reference, "data_summary", data.data_summary, checkpoint_path, "data_reference"
    )
    input_files = artifacts.require_mapping(
        data_reference, "input_files", checkpoint_path
    )
    for input_name, expected in data.input_fingerprints.items():
        actual = artifacts.require_mapping(input_files, input_name, checkpoint_path)
        artifacts.require_metadata_value(
            actual,
            "sha256",
            expected["sha256"],
            checkpoint_path,
            f"data_reference.input_files.{input_name}",
        )


def _checkpoint_training_config(
    context: BootstrapContext,
    task: Mapping[str, Any],
    selected: Mapping[str, float],
    selection_status: str,
    actual_seed: int,
    final_phi: float,
) -> Dict[str, Any]:
    extras = dict(context.adapter.checkpoint_training_extras(task))
    return dict(
        core_experiment.checkpoint_training_config(
            task=task,
            selected=selected,
            selection_status=selection_status,
            actual_seed=actual_seed,
            final_phi=final_phi,
            config=context.adapter.config,
            extras=extras,
        )
    )


def _source_selection(
    context: BootstrapContext,
    checkpoint: Mapping[str, Any],
    checkpoint_path: Path,
    config: SourceConfig,
) -> Tuple[Dict[str, float], str, Optional[float], float]:
    training_outcome = artifacts.require_mapping(
        checkpoint, "training_outcome", checkpoint_path
    )
    final_phi = float(training_outcome.get("final_phi", np.nan))
    if not np.isfinite(final_phi) or not (
        context.settings.phi_lower_bound
        <= final_phi
        <= context.settings.phi_upper_bound
    ):
        raise ValueError(f"{checkpoint_path} has invalid final_phi")

    cv_selection = artifacts.require_mapping(checkpoint, "cv_selection", checkpoint_path)
    selection_status = str(cv_selection.get("selection_status"))
    if selection_status not in {"selected_by_cv", "fallback_all_candidates_failed"}:
        raise ValueError(f"{checkpoint_path} has invalid CV selection status")
    selected_raw = artifacts.require_mapping(
        cv_selection, "selected_hyperparameters", checkpoint_path
    )
    if set(selected_raw) != {"dynamics_loss_weight", "biomass_dynamics_weight"}:
        raise ValueError(f"{checkpoint_path} has invalid selected hyperparameters")
    selected = {key: float(value) for key, value in selected_raw.items()}
    candidates = context.candidate_hyperparameters()
    if selected not in candidates:
        raise ValueError(f"{checkpoint_path} selected weights are outside the CV grid")
    artifacts.require_metadata_value(
        cv_selection,
        "candidate_hyperparameters",
        candidates,
        checkpoint_path,
        "cv_selection",
    )
    expected_cv = {
        "n_folds": context.settings.cv_folds,
        "split_unit": "subject",
        "trajectory_unit": "(subject, replicate)",
        "replicate_policy": "all_replicates_of_a_subject_share_one_fold",
        "split_seed": context.settings.training_seed,
        "parallel_jobs": context.settings.cv_parallel_jobs,
        "validation_metric": SOURCE_CV_VALIDATION_METRIC,
        "validation_pair_policy": SOURCE_CV_VALIDATION_PAIR_POLICY,
        "candidate_grid": "dynamics_loss_weight_x_biomass_dynamics_weight",
    }
    for key, value in expected_cv.items():
        artifacts.require_metadata_value(
            cv_selection, key, value, checkpoint_path, "cv_selection"
        )

    raw_best = cv_selection.get("best_validation_nb_nll")
    if selection_status == "selected_by_cv":
        best_score = float(raw_best)
        if not np.isfinite(best_score) or best_score < 0.0:
            raise ValueError(f"{checkpoint_path} has invalid best validation NLL")
    else:
        if raw_best is not None or selected != SOURCE_CV_FALLBACK_HYPERPARAMETERS:
            raise ValueError(f"{checkpoint_path} has inconsistent CV fallback metadata")
        best_score = None

    training_config = artifacts.require_mapping(
        checkpoint, "training_config", checkpoint_path
    )
    actual_seed = int(training_config.get("training_seed", -1))
    expected_training = _checkpoint_training_config(
        context=context,
        task=config.as_outer_task(context.adapter),
        selected=selected,
        selection_status=selection_status,
        actual_seed=actual_seed,
        final_phi=final_phi,
    )
    for key, value in expected_training.items():
        artifacts.require_metadata_value(
            training_config, key, value, checkpoint_path, "training_config"
        )
    return selected, selection_status, best_score, final_phi


def load_source_bundle(
    context: BootstrapContext, config: SourceConfig
) -> SourceBundle:
    validate_runtime_contract(context)
    data = context.adapter.load_study_data_for_key(config.dataset_key)
    core_data.validate_loaded_study_data(data)
    prepared = core_data.prepare_study_data(data, context.adapter.config)
    checkpoint_path = source_checkpoint_path(context, config)
    checkpoint = core_checkpoint.load_checkpoint(checkpoint_path)
    artifacts.require_metadata_value(
        checkpoint,
        "format_version",
        context.adapter.checkpoint_format_version,
        checkpoint_path,
        "checkpoint",
    )
    artifacts.require_metadata_value(
        checkpoint,
        "experiment_name",
        context.source_experiment_name,
        checkpoint_path,
        "checkpoint",
    )
    _validate_model_config(
        context,
        artifacts.require_mapping(checkpoint, "model_config", checkpoint_path),
        checkpoint_path,
        prepared,
        config,
    )
    _validate_data_reference(
        artifacts.require_mapping(checkpoint, "data_reference", checkpoint_path),
        checkpoint_path,
        data,
    )
    selected, selection_status, best_score, final_phi = _source_selection(
        context, checkpoint, checkpoint_path, config
    )

    model, trajectory = core_checkpoint.restore_model_and_trajectory(
        checkpoint=checkpoint,
        data=data,
        prepared=prepared,
        task=config.as_outer_task(context.adapter),
        config=context.adapter.config,
    )
    loaded_phi = float(core_training.learned_phi(model).item())
    if not artifacts.values_match(loaded_phi, final_phi):
        raise ValueError(f"{checkpoint_path} final_phi does not match model state")
    if not all(torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise ValueError(f"{checkpoint_path} model contains nonfinite parameters")
    if not all(
        torch.isfinite(parameter).all().item() for parameter in trajectory.parameters()
    ):
        raise ValueError(f"{checkpoint_path} trajectory contains nonfinite parameters")

    return SourceBundle(
        config=config,
        data=data,
        prepared=prepared,
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=artifacts.sha256_file(checkpoint_path),
        selected_dynamics_loss_weight=selected["dynamics_loss_weight"],
        selected_biomass_dynamics_weight=selected["biomass_dynamics_weight"],
        selection_status=selection_status,
        best_validation_nb_nll=best_score,
        sampling_phi=loaded_phi,
        model=model,
        trajectory=trajectory,
    )


flattened_counts = core_data.flattened_counts
flattened_mask = core_data.flattened_mask


@dataclass(frozen=True)
class ObservationPlan:
    active_mask: np.ndarray
    sampled_endpoint_mask: np.ndarray
    fixed_time_zero_mask: np.ndarray


def build_observation_plan(data: Any) -> ObservationPlan:
    core_data.validate_loaded_study_data(data)
    n_trajectories = len(data.times_list)
    aligned_lengths = {
        len(data.trajectory_names),
        len(data.subject_names),
        len(data.replicate_names),
        len(data.community_names),
        len(data.counts_list),
        len(data.mask_list),
        len(data.initial_relative_list),
        n_trajectories,
    }
    if aligned_lengths != {n_trajectories} or n_trajectories == 0:
        raise ValueError("Loaded trajectory collections are not aligned")

    active_mask = flattened_mask(data)
    fixed_time_zero_mask = np.zeros(active_mask.shape[0], dtype=bool)
    sampled_endpoint_mask = np.ones(active_mask.shape[0], dtype=bool)
    offset = 0
    for trajectory_idx, (times, counts, mask, initial_relative) in enumerate(
        zip(
            data.times_list,
            data.counts_list,
            data.mask_list,
            data.initial_relative_list,
        )
    ):
        times = np.asarray(times, dtype=float)
        counts = np.asarray(counts, dtype=float)
        mask = np.asarray(mask, dtype=bool)
        initial_relative = np.asarray(initial_relative, dtype=float)
        if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
            raise ValueError(f"Trajectory {trajectory_idx} has invalid times")
        if not np.isclose(times[0], 0.0) or np.any(np.diff(times) <= 0.0):
            raise ValueError(
                f"Trajectory {trajectory_idx} must begin at 0 and increase strictly"
            )
        if counts.shape != mask.shape or counts.shape != initial_relative.shape:
            raise ValueError(f"Trajectory {trajectory_idx} arrays have different shapes")
        if counts.shape[0] != len(times) or not np.all(mask == mask[:1]):
            raise ValueError(f"Trajectory {trajectory_idx} is not time aligned")
        fixed_time_zero_mask[offset] = True
        sampled_endpoint_mask[offset] = False
        offset += len(times)
    if offset != active_mask.shape[0]:
        raise RuntimeError("Observation-plan offsets do not cover all rows")
    if np.any(fixed_time_zero_mask & sampled_endpoint_mask) or not np.all(
        fixed_time_zero_mask | sampled_endpoint_mask
    ):
        raise RuntimeError("Observation roles do not partition all rows")
    return ObservationPlan(
        active_mask=active_mask,
        sampled_endpoint_mask=sampled_endpoint_mask,
        fixed_time_zero_mask=fixed_time_zero_mask,
    )


@dataclass(frozen=True)
class CountsArtifact:
    counts: np.ndarray
    bootstrap_seed: int
    source_checkpoint_sha256: str
    zero_depth_redraw_count: int
    fixed_time_zero_count: int
    sampled_endpoint_count: int
    path: Path
    sha256: str


def validate_bootstrap_counts(
    counts: np.ndarray,
    plan: ObservationPlan,
    owner: Path,
    canonical_counts: np.ndarray,
) -> np.ndarray:
    counts = np.asarray(counts)
    canonical_counts = np.asarray(canonical_counts)
    if counts.shape != plan.active_mask.shape or canonical_counts.shape != counts.shape:
        raise ValueError(f"{owner} count arrays do not match the active mask")
    if counts.dtype.kind not in {"i", "u"} or np.any(counts < 0):
        raise ValueError(f"{owner} counts must be nonnegative integers")
    if np.any(counts[~plan.active_mask] != 0):
        raise ValueError(f"{owner} contains reads for inactive taxa")
    active_depth = np.sum(np.where(plan.active_mask, counts, 0), axis=1)
    invalid_endpoint = plan.sampled_endpoint_mask & (active_depth <= 0)
    if np.any(invalid_endpoint):
        raise ValueError(
            f"{owner} has zero-depth sampled endpoints "
            f"{np.flatnonzero(invalid_endpoint).tolist()}"
        )
    canonical_active = np.where(plan.active_mask, canonical_counts, 0)
    if not np.array_equal(
        counts[plan.fixed_time_zero_mask],
        canonical_active[plan.fixed_time_zero_mask],
    ):
        raise ValueError(f"{owner} changed observed time-zero counts")
    return np.ascontiguousarray(counts, dtype=np.int64)


def _npz_scalar(result: Mapping[str, Any], key: str, owner: Path) -> Any:
    if key not in result:
        raise KeyError(f"{owner} is missing array {key!r}")
    value = np.asarray(result[key])
    if value.ndim != 0:
        raise ValueError(f"{owner} array {key!r} must be scalar")
    return value.item()


def load_counts_artifact(
    context: BootstrapContext,
    path: Path,
    expected_seed: int,
    expected_source_sha256: str,
    expected_taxon_names: List[str],
    canonical_data: Any,
    expected_sampling_phi: float,
) -> CountsArtifact:
    validate_bootstrap_seed(context, expected_seed)
    if not path.is_file():
        raise FileNotFoundError(f"Bootstrap counts not found: {path}")
    plan = build_observation_plan(canonical_data)
    expected_arrays = {
        "format_version",
        "counts",
        "bootstrap_seed",
        "source_checkpoint_sha256",
        "taxon_names",
        "sample_count",
        "zero_depth_redraw_count",
        "fixed_time_zero_count",
        "sampled_endpoint_count",
        "sampling_mode",
        "initial_condition_policy",
        "endpoint_sampling_policy",
        "zero_depth_redraw_policy",
        "source_sampling_phi",
    }
    try:
        with np.load(path, allow_pickle=False) as result:
            if set(result.files) != expected_arrays:
                raise ValueError(
                    f"expected arrays {sorted(expected_arrays)}, got {sorted(result.files)}"
                )
            counts = validate_bootstrap_counts(
                result["counts"], plan, path, flattened_counts(canonical_data)
            )
            saved = {
                key: _npz_scalar(result, key, path)
                for key in expected_arrays - {"counts", "taxon_names"}
            }
            saved_taxa = np.asarray(result["taxon_names"]).astype(str).tolist()
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Invalid bootstrap-count artifact {path}: {exc}") from exc

    expected = {
        "format_version": COUNTS_FORMAT_VERSION,
        "bootstrap_seed": expected_seed,
        "source_checkpoint_sha256": expected_source_sha256,
        "sample_count": plan.active_mask.shape[0],
        "fixed_time_zero_count": int(plan.fixed_time_zero_mask.sum()),
        "sampled_endpoint_count": int(plan.sampled_endpoint_mask.sum()),
        "sampling_mode": BOOTSTRAP_MODE,
        "initial_condition_policy": INITIAL_CONDITION_POLICY,
        "endpoint_sampling_policy": ENDPOINT_SAMPLING_POLICY,
        "zero_depth_redraw_policy": ZERO_DEPTH_REDRAW_POLICY,
        "source_sampling_phi": expected_sampling_phi,
    }
    for key, value in expected.items():
        if not artifacts.values_match(saved[key], value):
            raise ValueError(f"{path} has {key}={saved[key]!r}; expected {value!r}")
    if saved_taxa != expected_taxon_names:
        raise ValueError(f"{path} taxon ordering differs from the source data")
    redraw_count = int(saved["zero_depth_redraw_count"])
    if redraw_count < 0:
        raise ValueError(f"{path} has a negative redraw count")
    return CountsArtifact(
        counts=counts,
        bootstrap_seed=int(saved["bootstrap_seed"]),
        source_checkpoint_sha256=str(saved["source_checkpoint_sha256"]),
        zero_depth_redraw_count=redraw_count,
        fixed_time_zero_count=int(saved["fixed_time_zero_count"]),
        sampled_endpoint_count=int(saved["sampled_endpoint_count"]),
        path=path,
        sha256=artifacts.sha256_file(path),
    )


def build_bootstrap_data(
    context: BootstrapContext, canonical_data: Any, counts: np.ndarray
) -> Any:
    plan = build_observation_plan(canonical_data)
    counts = validate_bootstrap_counts(
        counts, plan, Path("<memory>"), flattened_counts(canonical_data)
    )
    trajectory_lengths = [len(times) for times in canonical_data.times_list]
    split_indices = np.cumsum(trajectory_lengths)[:-1]
    counts_list = [
        np.ascontiguousarray(part, dtype=np.float64)
        for part in np.split(counts, split_indices, axis=0)
    ]
    initial_relative_list: List[np.ndarray] = []
    for trajectory_idx, (trajectory_counts, mask, canonical_relative) in enumerate(
        zip(
            counts_list,
            canonical_data.mask_list,
            canonical_data.initial_relative_list,
        )
    ):
        relative = core_data.masked_counts_to_composition(
            counts=trajectory_counts,
            active_mask=np.asarray(mask, dtype=bool),
            pseudocount=context.settings.count_pseudocount,
        )
        if not np.allclose(
            relative[0],
            np.asarray(canonical_relative, dtype=float)[0],
            rtol=1e-7,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Bootstrap changed trajectory {trajectory_idx} time-zero composition"
            )
        initial_relative_list.append(np.ascontiguousarray(relative, dtype=np.float64))
    result = replace(
        canonical_data,
        counts_list=counts_list,
        initial_relative_list=initial_relative_list,
    )
    core_data.validate_loaded_study_data(result)
    return result


def _validate_bootstrap_training_config(
    context: BootstrapContext,
    training_config: Mapping[str, Any],
    checkpoint_path: Path,
    bundle: SourceBundle,
    counts_artifact: CountsArtifact,
    bootstrap_seed: int,
    final_phi: float,
) -> None:
    actual_seed = int(training_config.get("training_seed", -1))
    if actual_seed not in range(
        context.settings.training_seed,
        context.settings.training_seed + context.settings.max_training_attempts,
    ):
        raise ValueError(f"{checkpoint_path} has invalid retry training seed")
    task = bundle.config.as_outer_task(context.adapter)
    expected = _checkpoint_training_config(
        context=context,
        task=task,
        selected=bundle.selected_hyperparameters(),
        selection_status=bundle.selection_status,
        actual_seed=actual_seed,
        final_phi=final_phi,
    )
    expected.update(
        {
            "weight_selection": BOOTSTRAP_HYPERPARAMETER_POLICY,
            "experiment_name": context.bootstrap_experiment_name,
            "source_experiment_name": context.source_experiment_name,
            "source_model_dir": str(source_model_dir(context, bundle.config).resolve()),
            "source_checkpoint": str(
                source_checkpoint_path(context, bundle.config).resolve()
            ),
            "source_checkpoint_sha256": bundle.checkpoint_sha256,
            "source_sampling_phi": bundle.sampling_phi,
            "bootstrap_mode": BOOTSTRAP_MODE,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_counts_path": str(counts_artifact.path.resolve()),
            "bootstrap_counts_sha256": counts_artifact.sha256,
            "zero_depth_redraw_count": counts_artifact.zero_depth_redraw_count,
            "fixed_time_zero_count": counts_artifact.fixed_time_zero_count,
            "sampled_endpoint_count": counts_artifact.sampled_endpoint_count,
            "initial_condition_policy": INITIAL_CONDITION_POLICY,
            "endpoint_sampling_policy": ENDPOINT_SAMPLING_POLICY,
            "zero_depth_redraw_policy": ZERO_DEPTH_REDRAW_POLICY,
        }
    )
    for key, value in expected.items():
        artifacts.require_metadata_value(
            training_config, key, value, checkpoint_path, "training_config"
        )


def validate_bootstrap_checkpoint(
    context: BootstrapContext,
    checkpoint: Mapping[str, Any],
    checkpoint_path: Path,
    bootstrap_seed: int,
    counts_artifact: CountsArtifact,
    prepared: Any,
    bundle: SourceBundle,
) -> None:
    validate_bootstrap_seed(context, bootstrap_seed)
    artifacts.require_metadata_value(
        checkpoint,
        "format_version",
        context.adapter.checkpoint_format_version,
        checkpoint_path,
        "checkpoint",
    )
    artifacts.require_metadata_value(
        checkpoint,
        "experiment_name",
        context.bootstrap_experiment_name,
        checkpoint_path,
        "checkpoint",
    )
    _validate_model_config(
        context,
        artifacts.require_mapping(checkpoint, "model_config", checkpoint_path),
        checkpoint_path,
        prepared,
        bundle.config,
    )
    artifacts.require_mapping(checkpoint, "model_state_dict", checkpoint_path)
    artifacts.require_mapping(checkpoint, "trajectory_state_dict", checkpoint_path)
    training_outcome = artifacts.require_mapping(
        checkpoint, "training_outcome", checkpoint_path
    )
    final_phi = float(training_outcome.get("final_phi", np.nan))
    if not np.isfinite(final_phi) or not (
        context.settings.phi_lower_bound
        <= final_phi
        <= context.settings.phi_upper_bound
    ):
        raise ValueError(f"{checkpoint_path} has invalid bootstrap final_phi")
    state_phi = core_checkpoint.learned_phi_from_state(
        checkpoint,
        context.adapter.config,
    )
    if not artifacts.values_match(state_phi, final_phi):
        raise ValueError(f"{checkpoint_path} final_phi differs from model state")
    _validate_bootstrap_training_config(
        context,
        artifacts.require_mapping(checkpoint, "training_config", checkpoint_path),
        checkpoint_path,
        bundle,
        counts_artifact,
        bootstrap_seed,
        final_phi,
    )

    reuse = artifacts.require_mapping(checkpoint, "hyperparameter_reuse", checkpoint_path)
    artifacts.require_metadata_value(
        reuse,
        "policy",
        BOOTSTRAP_HYPERPARAMETER_POLICY,
        checkpoint_path,
        "hyperparameter_reuse",
    )
    artifacts.require_metadata_value(
        reuse,
        "selected_hyperparameters",
        bundle.selected_hyperparameters(),
        checkpoint_path,
        "hyperparameter_reuse",
    )
    artifacts.require_metadata_value(
        reuse,
        "source_selection_status",
        bundle.selection_status,
        checkpoint_path,
        "hyperparameter_reuse",
    )
    artifacts.require_metadata_value(
        reuse,
        "source_best_validation_nb_nll",
        bundle.best_validation_nb_nll,
        checkpoint_path,
        "hyperparameter_reuse",
    )

    data_reference = artifacts.require_mapping(checkpoint, "data_reference", checkpoint_path)
    _validate_data_reference(data_reference, checkpoint_path, bundle.data)
    bootstrap_counts = artifacts.require_mapping(
        data_reference, "bootstrap_counts", checkpoint_path
    )
    artifacts.require_metadata_value(
        bootstrap_counts,
        "path",
        str(counts_artifact.path.resolve()),
        checkpoint_path,
        "data_reference.bootstrap_counts",
    )
    artifacts.require_metadata_value(
        bootstrap_counts,
        "sha256",
        counts_artifact.sha256,
        checkpoint_path,
        "data_reference.bootstrap_counts",
    )
    artifacts.require_metadata_value(
        data_reference,
        "source_checkpoint_sha256",
        bundle.checkpoint_sha256,
        checkpoint_path,
        "data_reference",
    )
    artifacts.require_metadata_value(
        data_reference,
        "bootstrap_counts_sha256",
        counts_artifact.sha256,
        checkpoint_path,
        "data_reference",
    )


def load_bootstrap_checkpoint(
    context: BootstrapContext,
    bundle: SourceBundle,
    bootstrap_seed: int,
    counts_artifact: CountsArtifact,
    prepared: Any,
) -> Dict[str, Any]:
    checkpoint_path = bootstrap_checkpoint_path(
        context, bundle.config, bootstrap_seed
    )
    checkpoint = core_checkpoint.load_checkpoint(checkpoint_path)
    validate_bootstrap_checkpoint(
        context=context,
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        bootstrap_seed=bootstrap_seed,
        counts_artifact=counts_artifact,
        prepared=prepared,
        bundle=bundle,
    )
    return checkpoint


def constrained_A_from_checkpoint(
    context: BootstrapContext, checkpoint: Mapping[str, Any]
) -> np.ndarray:
    return core_checkpoint.constrained_A_from_checkpoint(
        checkpoint=checkpoint,
        config=context.adapter.config,
    )


def post_estimation_transformation(
    interactions: np.ndarray, pair_support_mask: np.ndarray
) -> np.ndarray:
    """Apply the post-estimation column shift and diagonal transformation.

    Column medians use only supported off-diagonal interactions.
    """
    interactions = np.asarray(interactions, dtype=float)
    if (
        interactions.ndim != 2
        or interactions.shape[0] == 0
        or interactions.shape[0] != interactions.shape[1]
        or not np.all(np.isfinite(interactions))
    ):
        raise ValueError("Interaction matrix must be finite, nonempty, and square")
    support = np.asarray(pair_support_mask)
    if (
        support.dtype != np.bool_
        or support.shape != interactions.shape
        or not np.array_equal(support, support.T)
    ):
        raise ValueError(
            "Pair-support mask must be boolean, symmetric, and match the "
            "interaction matrix shape"
        )
    n_taxa = interactions.shape[0]
    column_medians = np.empty(n_taxa, dtype=float)
    for column_idx in range(n_taxa):
        supported_rows = support[:, column_idx] & (np.arange(n_taxa) != column_idx)
        if not np.any(supported_rows):
            raise ValueError(
                "No supported off-diagonal interaction is available for "
                f"column {column_idx}"
            )
        column_medians[column_idx] = np.median(
            interactions[supported_rows, column_idx]
        )
    transformed = interactions - column_medians[None, :]
    centered_diagonal = np.diag(transformed).copy()
    np.fill_diagonal(transformed, -np.abs(centered_diagonal))
    return transformed


def represent_A(
    interactions: np.ndarray,
    a_representation: str,
    *,
    pair_support_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Represent a matrix using the source support supplied by shared analysis.

    Matrix-only raw-A calls remain valid. The post-estimation transformation
    requires a source-data-derived mask because A cannot supply that support.
    """
    validate_a_representation(a_representation)
    interactions = np.asarray(interactions, dtype=float)
    if (
        interactions.ndim != 2
        or interactions.shape[0] == 0
        or interactions.shape[0] != interactions.shape[1]
        or not np.all(np.isfinite(interactions))
    ):
        raise ValueError("Interaction matrix must be finite, nonempty, and square")
    if a_representation == RAW_A_REPRESENTATION:
        return interactions.copy()
    if pair_support_mask is None:
        raise ValueError(
            "post_estimation_transformation requires pair support "
            "from source LoadedStudyData; "
            "use calculate_ci(..., source_data=...) for automatic support"
        )
    return post_estimation_transformation(interactions, pair_support_mask)
