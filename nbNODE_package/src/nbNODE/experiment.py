"""Dataset-neutral nbNODE experiment orchestration."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple
import os
import sys
import time

import numpy as np
import torch

from . import checkpoint, model, training
from .artifacts import (
    atomic_torch_save,
    require_mapping,
    require_metadata_value,
    setup_logging,
    sha256_file,
)
from .config_schema import ExperimentConfig
from .data import (
    LoadedStudyData,
    masked_counts_to_composition,
    prepare_study_data,
    validate_loaded_study_data,
)


# These are algorithm contracts, not experiment knobs.
FALLBACK_HYPERPARAMETERS = {
    "dynamics_loss_weight": 1e4,
    "biomass_dynamics_weight": 100.0,
}
VALIDATION_METRIC = (
    "mean_masked_active_taxon_conditional_reconstruction_NB_NLL"
)
VALIDATION_PAIR_POLICY = (
    "held_out_subject_pair_uses_observed_endpoint_forward_difference_"
    "to_reconstruct_begin_biomass"
)


def configure_worker(config: ExperimentConfig) -> None:
    """Configure a worker process for deterministic numerical work."""

    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    torch.set_num_threads(1)
    runtime_device = torch.device(
        "cpu" if config.force_cpu or not torch.cuda.is_available() else "cuda"
    )
    model.configure_runtime(
        runtime_device=runtime_device,
        experiment_config=config,
    )


def float_to_path_token(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".")


def dynamics_weights_for_loss(
    config: ExperimentConfig,
    loss_type: str,
) -> List[float]:
    if loss_type == config.dynamics_loss_type:
        return [float(value) for value in config.dynamics_loss_weights]
    raise ValueError(f"Unknown dynamics loss type: {loss_type!r}")


def cv_hyperparameter_candidates(
    config: ExperimentConfig,
    loss_type: str,
) -> List[Dict[str, float]]:
    return [
        {
            "dynamics_loss_weight": float(dynamics_weight),
            "biomass_dynamics_weight": float(biomass_weight),
        }
        for dynamics_weight in dynamics_weights_for_loss(config, loss_type)
        for biomass_weight in config.biomass_dynamics_weights
    ]


def result_variant_suffix(
    dynamics_loss_type: str,
) -> Path:
    """Return the loss-specific result-path suffix."""

    return Path(f"dynloss_{dynamics_loss_type}")


def validate_contract(adapter: Any) -> None:
    adapter.validate_contract()
    config = adapter.config
    training.validate_unique_parameter_grid(
        {
            "dynamics_loss_weights": list(config.dynamics_loss_weights),
            "biomass_dynamics_weights": list(config.biomass_dynamics_weights),
        }
    )
    candidates = cv_hyperparameter_candidates(
        config,
        config.dynamics_loss_type,
    )
    if FALLBACK_HYPERPARAMETERS not in candidates:
        raise RuntimeError("Fixed CV fallback is not in the candidate grid")
    if adapter.experiment_name != "nbNODE":
        raise RuntimeError("The public experiment name must be 'nbNODE'")
    if adapter.checkpoint_format_version != checkpoint.CHECKPOINT_FORMAT_VERSION:
        raise RuntimeError("Adapter checkpoint format version is inconsistent")


def fit_study_model(
    data: Any,
    task: Dict[str, Any],
    initial_seed: int,
    run_label: str,
    config: ExperimentConfig,
) -> Optional[training.FittedStudyModel]:
    prepared = prepare_study_data(data, config)
    print(
        f"{run_label} | subjects={len(data.subject_names)}, "
        f"observations={prepared.initial_relative.shape[0]}, "
        f"pairs={prepared.target_counts_next.shape[0]}, "
        f"dynw={task['dynamics_loss_weight']:.6g}, "
        f"biomassw={task['biomass_dynamics_weight']:.6g}, "
        f"lambda={task['lambda_ridge']:.6g}"
    )
    for attempt_idx in range(config.max_training_attempts):
        attempt_seed = initial_seed + attempt_idx
        try:
            fitted_model = model.build_model(
                n_taxa=len(data.taxon_names),
                seed=attempt_seed,
                bnn_layers=task["bnn_layers"],
            )
            training.attach_learned_phi(
                model=fitted_model,
                initial_value=config.phi_initial_value,
                lower_bound=config.phi_lower_bound,
                upper_bound=config.phi_upper_bound,
            )
            trajectory = model.MaskedLatentRelativeTrajectory(
                initial_relative=prepared.initial_relative,
                active_mask=prepared.observation_mask,
            ).to(model.device)

            def calculate_loss() -> Dict[str, torch.Tensor]:
                return model.compute_loss_components(
                    fitted_model,
                    trajectory,
                    prepared,
                    task,
                )

            history, epochs_completed, stop_reason = training.train_model(
                model=fitted_model,
                trajectory=trajectory,
                calculate_loss=calculate_loss,
                epochs=config.epochs,
                lr=config.learning_rate,
                early_stop_patience=config.early_stop_patience,
                early_stop_min_delta=config.early_stop_min_delta,
                log_every=config.log_every,
            )
            return training.FittedStudyModel(
                model=fitted_model,
                trajectory=trajectory,
                prepared=prepared,
                history=history,
                training_seed=attempt_seed,
                attempt_number=attempt_idx + 1,
                epochs_completed=epochs_completed,
                stop_reason=stop_reason,
            )
        except Exception as exc:
            if not model.is_underflow_error(exc):
                raise RuntimeError(
                    f"{run_label} failed with {type(exc).__name__}: {exc}"
                ) from exc
            print(
                f"numerical underflow | run={run_label} | "
                f"attempt={attempt_idx + 1}/{config.max_training_attempts} | "
                f"seed={attempt_seed} | error={exc}",
                file=sys.stderr,
            )
    return None


def evaluate_validation_nb_loss(
    fitted: training.FittedStudyModel,
    data: LoadedStudyData,
    config: ExperimentConfig,
) -> Dict[str, Any]:
    prepared = prepare_study_data(data, config)
    return model.evaluate_validation_nb_loss(fitted.model, prepared)


def checkpoint_training_config(
    task: Mapping[str, Any],
    selected: Mapping[str, float],
    selection_status: str,
    actual_seed: int,
    final_phi: float,
    config: ExperimentConfig,
    extras: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build common training metadata with fixed algorithm descriptions."""

    if not np.isfinite(final_phi) or not (
        config.phi_lower_bound <= final_phi <= config.phi_upper_bound
    ):
        raise ValueError("final_phi is outside the configured bounds")
    result: Dict[str, Any] = {
        "training_seed": int(actual_seed),
        "training_seed_base": config.training_seed,
        "force_cpu": config.force_cpu,
        "epochs_requested": config.epochs,
        "learning_rate": config.learning_rate,
        "early_stop_patience": config.early_stop_patience,
        "early_stop_min_delta": config.early_stop_min_delta,
        "log_every": config.log_every,
        "max_training_attempts": config.max_training_attempts,
        "underflow_error_token": config.underflow_error_token,
        "count_pseudocount": config.count_pseudocount,
        "lambda_ridge": float(task["lambda_ridge"]),
        "dynamics_loss_type": str(task["dynamics_loss_type"]),
        "dynamics_loss_weight": float(selected["dynamics_loss_weight"]),
        "biomass_dynamics_loss_type": "log_mse",
        "biomass_dynamics_weight": float(
            selected["biomass_dynamics_weight"]
        ),
        "biomass_log_mse_eps": config.biomass_log_mse_eps,
        "loss_reduction": "mean",
        "simplex_eps": config.simplex_eps,
        "inactive_taxa_policy": "masked_from_model_and_losses",
        "phi_reparameterization": "softplus",
        "phi_initial_value": config.phi_initial_value,
        "phi_lower_bound": config.phi_lower_bound,
        "phi_upper_bound": config.phi_upper_bound,
        "phi_estimation": "independent_per_cv_fold_and_full_data_refit",
        "weight_selection": (
            f"subject_grouped_{config.cv_folds}fold_"
            "conditional_reconstruction_NB_NLL"
            if selection_status == "selected_by_cv"
            else "configured_fallback_after_all_cv_candidates_failed"
        ),
    }
    if extras:
        overlap = set(result).intersection(extras)
        if overlap:
            raise ValueError(
                f"Training-config extras replace shared keys: {sorted(overlap)}"
            )
        result.update(extras)
    return result


def validate_existing_checkpoint_compatibility(
    adapter: Any,
    task: Mapping[str, Any],
    checkpoint_path: Path,
) -> None:
    """Reject a stale checkpoint that collides with the compact result path."""

    payload = checkpoint.load_checkpoint(checkpoint_path)
    require_metadata_value(
        payload,
        "format_version",
        checkpoint.CHECKPOINT_FORMAT_VERSION,
        checkpoint_path,
        "checkpoint",
    )
    require_metadata_value(
        payload,
        "experiment_name",
        adapter.experiment_name,
        checkpoint_path,
        "checkpoint",
    )
    config = adapter.config
    model_config = require_mapping(payload, "model_config", checkpoint_path)
    expected_model = {
        "bnn_layers": int(task["bnn_layers"]),
        "bnn_hidden_dim": config.bnn_hidden_dim,
        "growth_rate_parameterization": "softplus_positive",
        "interaction_diagonal_parameterization": "negative_softplus",
        "biomass_explicit_loss": "log_mse",
    }
    for key, expected in expected_model.items():
        require_metadata_value(
            model_config,
            key,
            expected,
            checkpoint_path,
            "model_config",
        )
    expected_hidden_dim = (
        int(model_config["n_taxa"])
        if config.bnn_hidden_dim is None
        else int(config.bnn_hidden_dim)
    )
    require_metadata_value(
        model_config,
        "bnn_hidden_dim_effective",
        expected_hidden_dim,
        checkpoint_path,
        "model_config",
    )

    training_outcome = require_mapping(
        payload, "training_outcome", checkpoint_path
    )
    final_phi = float(training_outcome.get("final_phi", np.nan))
    cv_selection = require_mapping(payload, "cv_selection", checkpoint_path)
    selection_status = str(cv_selection.get("selection_status"))
    if selection_status not in {
        "selected_by_cv",
        "fallback_all_candidates_failed",
    }:
        raise ValueError(
            f"{checkpoint_path} has invalid CV selection status"
        )
    selected_raw = require_mapping(
        cv_selection, "selected_hyperparameters", checkpoint_path
    )
    if set(selected_raw) != {
        "dynamics_loss_weight",
        "biomass_dynamics_weight",
    }:
        raise ValueError(
            f"{checkpoint_path} has invalid selected hyperparameters"
        )
    selected = {key: float(value) for key, value in selected_raw.items()}
    candidates = cv_hyperparameter_candidates(
        config, str(task["dynamics_loss_type"])
    )
    if selected not in candidates:
        raise ValueError(
            f"{checkpoint_path} selected weights are outside the current grid"
        )
    training_config = require_mapping(
        payload, "training_config", checkpoint_path
    )
    actual_seed = int(training_config.get("training_seed", -1))
    if actual_seed not in range(
        config.training_seed,
        config.training_seed + config.max_training_attempts,
    ):
        raise ValueError(
            f"{checkpoint_path} has an incompatible retry training seed"
        )
    expected_training = checkpoint_training_config(
        task=task,
        selected=selected,
        selection_status=selection_status,
        actual_seed=actual_seed,
        final_phi=final_phi,
        config=config,
        extras=adapter.checkpoint_training_extras(task),
    )
    for key, expected in expected_training.items():
        require_metadata_value(
            training_config,
            key,
            expected,
            checkpoint_path,
            "training_config",
        )
    expected_cv = {
        "n_folds": config.cv_folds,
        "split_unit": "subject",
        "trajectory_unit": "(subject, replicate)",
        "replicate_policy": "all_replicates_of_a_subject_share_one_fold",
        "split_seed": config.training_seed,
        "parallel_jobs": config.cv_parallel_jobs,
        "validation_metric": VALIDATION_METRIC,
        "validation_pair_policy": VALIDATION_PAIR_POLICY,
        "candidate_grid": (
            "dynamics_loss_weight_x_biomass_dynamics_weight"
        ),
        "candidate_hyperparameters": candidates,
    }
    for key, expected in expected_cv.items():
        require_metadata_value(
            cv_selection,
            key,
            expected,
            checkpoint_path,
            "cv_selection",
        )
    loaded = adapter.load_study_data_for_key(str(task["dataset_key"]))
    validate_loaded_study_data(loaded)
    data_reference = require_mapping(
        payload, "data_reference", checkpoint_path
    )
    require_metadata_value(
        data_reference,
        "taxon_names",
        loaded.taxon_names,
        checkpoint_path,
        "data_reference",
    )
    require_metadata_value(
        data_reference,
        "data_summary",
        loaded.data_summary,
        checkpoint_path,
        "data_reference",
    )
    input_files = require_mapping(
        data_reference, "input_files", checkpoint_path
    )
    for input_name, expected in loaded.input_fingerprints.items():
        actual = require_mapping(input_files, input_name, checkpoint_path)
        require_metadata_value(
            actual,
            "sha256",
            expected["sha256"],
            checkpoint_path,
            f"data_reference.input_files.{input_name}",
        )


def _source_checkpoint(
    adapter: Any,
    task: Mapping[str, Any],
    data: LoadedStudyData,
    fitted: training.FittedStudyModel,
    selected: Mapping[str, float],
    best_score: Optional[float],
    selection_status: str,
    candidates: List[Dict[str, float]],
    cv_results: List[Dict[str, Any]],
    fold_summaries: List[Dict[str, Any]],
    elapsed_seconds: float,
) -> Dict[str, Any]:
    config = adapter.config
    final_phi = float(training.learned_phi(fitted.model).item())
    return {
        "format_version": checkpoint.CHECKPOINT_FORMAT_VERSION,
        "experiment_name": adapter.experiment_name,
        "model_state_dict": fitted.model.state_dict(),
        "trajectory_state_dict": fitted.trajectory.state_dict(),
        "model_config": checkpoint.build_model_config(
            data=data,
            fitted=fitted,
            task=task,
            config=config,
            extras=adapter.model_config_extras(data, fitted),
        ),
        "training_config": checkpoint_training_config(
            task=task,
            selected=selected,
            selection_status=selection_status,
            actual_seed=fitted.training_seed,
            final_phi=final_phi,
            config=config,
            extras=adapter.checkpoint_training_extras(task),
        ),
        "cv_selection": {
            "selection_status": selection_status,
            "n_folds": config.cv_folds,
            "split_unit": "subject",
            "trajectory_unit": "(subject, replicate)",
            "replicate_policy": (
                "all_replicates_of_a_subject_share_one_fold"
            ),
            "split_seed": config.training_seed,
            "parallel_jobs": config.cv_parallel_jobs,
            "numerical_threads_per_worker": 1,
            "validation_metric": VALIDATION_METRIC,
            "validation_pair_policy": VALIDATION_PAIR_POLICY,
            "candidate_grid": (
                "dynamics_loss_weight_x_biomass_dynamics_weight"
            ),
            "candidate_hyperparameters": candidates,
            "best_validation_nb_nll": best_score,
            "selected_hyperparameters": dict(selected),
            "fold_summaries": fold_summaries,
            "candidate_results": cv_results,
        },
        "data_reference": {
            "input_files": data.input_fingerprints,
            "taxon_names": data.taxon_names,
            "data_summary": data.data_summary,
        },
        "training_outcome": {
            "attempt_number": fitted.attempt_number,
            "epochs_completed": fitted.epochs_completed,
            "stop_reason": fitted.stop_reason,
            "elapsed_seconds": float(elapsed_seconds),
            "history": fitted.history,
            "final_phi": final_phi,
        },
    }


def task_log_dir(adapter: Any, dataset_key: str, dynamics_loss_type: str) -> Path:
    log_variant_dir = getattr(adapter, "log_variant_dir", None)
    if log_variant_dir is not None:
        return Path(log_variant_dir(dataset_key, dynamics_loss_type))
    result_dir = Path(adapter.result_variant_dir(dataset_key, dynamics_loss_type))
    return adapter.log_root / result_dir.relative_to(adapter.checkpoint_root)


def run_one_task(adapter: Any, task: Dict[str, Any]) -> None:
    config = adapter.config
    result_dir = Path(task["result_dir"])
    checkpoint_path = Path(task["checkpoint_path"])
    result_dir.mkdir(parents=True, exist_ok=True)
    logger = None
    if config.save_logs:
        logger = setup_logging(
            task_log_dir(adapter, task["dataset_key"], task["dynamics_loss_type"])
        )
    try:
        start_time = time.time()
        data = adapter.load_study_data_for_key(task["dataset_key"])
        validate_loaded_study_data(data)
        candidates = cv_hyperparameter_candidates(
            config,
            task["dynamics_loss_type"],
        )
        print(
            f"starting real-data subject-grouped "
            f"{config.cv_folds}-fold CV | "
            f"trajectories={len(data.trajectory_names)} | "
            f"subjects={len(set(data.subject_names))} | "
            f"taxa={len(data.taxon_names)} | candidates={len(candidates)}"
        )
        for message in adapter.data_log_messages(data):
            print(message)

        selected, best_score, selection_status, cv_results, fold_summaries = (
            training.cross_validate_hyperparameters(
                data=data,
                cv_group_keys=list(data.subject_names),
                outer_task=task,
                candidates=candidates,
                fallback_hyperparameters=FALLBACK_HYPERPARAMETERS,
                n_folds=config.cv_folds,
                seed=config.training_seed,
                parallel_jobs=config.cv_parallel_jobs,
                max_training_attempts=config.max_training_attempts,
                configure_worker=partial(configure_worker, config),
                fit_model=partial(fit_study_model, config=config),
                evaluate_model=partial(
                    evaluate_validation_nb_loss,
                    config=config,
                ),
                is_underflow_error=model.is_underflow_error,
            )
        )
        final_task = {**task, **selected}
        final_fit = fit_study_model(
            data=data,
            task=final_task,
            initial_seed=config.training_seed,
            run_label="full_data_refit",
            config=config,
        )
        if final_fit is None:
            raise RuntimeError("Full-data refit failed after all retries")
        elapsed_seconds = time.time() - start_time
        payload = _source_checkpoint(
            adapter=adapter,
            task=task,
            data=data,
            fitted=final_fit,
            selected=selected,
            best_score=best_score,
            selection_status=selection_status,
            candidates=candidates,
            cv_results=cv_results,
            fold_summaries=fold_summaries,
            elapsed_seconds=elapsed_seconds,
        )
        atomic_torch_save(payload, checkpoint_path, temporary_policy="suffix_tmp")
        print(f"Finished in {elapsed_seconds:.2f}s")
    finally:
        if logger is not None:
            logger.close()


__all__ = [
    "FALLBACK_HYPERPARAMETERS",
    "VALIDATION_METRIC",
    "VALIDATION_PAIR_POLICY",
    "LoadedStudyData",
    "checkpoint_training_config",
    "configure_worker",
    "cv_hyperparameter_candidates",
    "fit_study_model",
    "float_to_path_token",
    "masked_counts_to_composition",
    "prepare_study_data",
    "result_variant_suffix",
    "sha256_file",
    "validate_existing_checkpoint_compatibility",
]
