"""Shared learned-dispersion training and grouped cross-validation helpers."""

from __future__ import annotations

from contextlib import redirect_stdout
from dataclasses import dataclass, fields, is_dataclass, replace
import math
import os
from typing import Any, Callable, Dict, Hashable, List, Mapping, Optional, Tuple

from joblib import Parallel, delayed, parallel_config
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedPhi(nn.Module):
    """One shared NB2 dispersion learned through a bounded softplus map."""

    def __init__(
        self,
        initial_value: float,
        lower_bound: float,
        upper_bound: float,
    ) -> None:
        super().__init__()
        if not 0 < lower_bound <= initial_value <= upper_bound:
            raise ValueError("Phi bounds must satisfy 0 < lower <= initial <= upper")
        self.lower_bound = float(lower_bound)
        self.upper_bound = float(upper_bound)
        raw_initial = math.log(math.expm1(float(initial_value)))
        self.raw_phi = nn.Parameter(torch.tensor(raw_initial, dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.clamp(
            F.softplus(self.raw_phi),
            min=self.lower_bound,
            max=self.upper_bound,
        )


def attach_learned_phi(
    model: nn.Module,
    initial_value: float,
    lower_bound: float,
    upper_bound: float,
) -> nn.Module:
    if hasattr(model, "phi_model"):
        raise RuntimeError("Model already owns a phi_model module")
    try:
        model_device = next(model.parameters()).device
    except StopIteration as exc:
        raise ValueError("Cannot attach learned phi to a parameterless model") from exc
    model.phi_model = LearnedPhi(
        initial_value=initial_value,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
    ).to(model_device)
    return model


def learned_phi(model: nn.Module) -> torch.Tensor:
    phi_model = getattr(model, "phi_model", None)
    if not isinstance(phi_model, LearnedPhi):
        raise TypeError("Model does not contain the expected LearnedPhi module")
    return phi_model()


def masked_negbin_nll_from_relative(
    relative_prediction: torch.Tensor,
    counts: torch.Tensor,
    active_mask: torch.Tensor,
    reduction: str,
    phi: torch.Tensor,
) -> torch.Tensor:
    """NB2 NLL over active taxa only, retaining gradients through ``phi``."""
    if relative_prediction.shape != counts.shape or counts.shape != active_mask.shape:
        raise ValueError("NB prediction, counts, and mask shapes must match")
    if active_mask.dtype != torch.bool:
        raise TypeError("active_mask must be a boolean tensor")
    if phi.ndim != 0:
        raise ValueError(f"phi must be scalar, got shape {tuple(phi.shape)}")
    if not bool(torch.isfinite(phi).item()) or bool((phi <= 0).item()):
        raise ValueError("NB dispersion must be finite and positive")

    counts = counts.to(
        dtype=relative_prediction.dtype,
        device=relative_prediction.device,
    )
    active_mask = active_mask.to(device=relative_prediction.device)
    masked_counts = torch.where(active_mask, counts, torch.zeros_like(counts))
    depth = masked_counts.sum(dim=-1, keepdim=True)
    if bool(torch.any(depth <= 0).item()):
        raise ValueError("Every NB observation must have positive active-taxon depth")

    observed = counts[active_mask]
    mu = (depth * relative_prediction)[active_mask]
    mu = mu.clamp_min(torch.finfo(mu.dtype).tiny)
    phi = phi.to(dtype=relative_prediction.dtype, device=relative_prediction.device)
    kappa = phi.reciprocal()
    log_kappa_mu = torch.log(kappa + mu)
    log_probability = (
        torch.lgamma(observed + kappa)
        - torch.lgamma(observed + 1.0)
        - torch.lgamma(kappa)
        + kappa * (torch.log(kappa) - log_kappa_mu)
        + observed * torch.log(mu)
        - observed * log_kappa_mu
    )
    nll = -log_probability
    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    raise ValueError(f"Unknown loss reduction: {reduction!r}")


@dataclass
class FittedStudyModel:
    model: nn.Module
    trajectory: nn.Module
    prepared: Any
    history: List[Dict[str, Any]]
    training_seed: int
    attempt_number: int
    epochs_completed: int
    stop_reason: str


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss = float("inf")
        self.wait = 0

    def update(self, loss_value: float) -> bool:
        if loss_value + self.min_delta < self.best_loss:
            self.best_loss = loss_value
            self.wait = 0
        else:
            self.wait += 1
        return self.wait >= self.patience


def train_model(
    model: nn.Module,
    trajectory: nn.Module,
    calculate_loss: Callable[[], Dict[str, torch.Tensor]],
    epochs: int,
    lr: float,
    early_stop_patience: int,
    early_stop_min_delta: float,
    log_every: int,
) -> Tuple[List[Dict[str, Any]], int, str]:
    trainable_parameters = [
        parameter
        for parameter in list(model.parameters()) + list(trajectory.parameters())
        if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("Training requires at least one trainable parameter")
    optimizer = torch.optim.LBFGS(
        trainable_parameters,
        lr=lr,
        tolerance_grad=1e-32,
        tolerance_change=1e-32,
        line_search_fn="strong_wolfe",
    )
    early_stopper = EarlyStopping(early_stop_patience, early_stop_min_delta)
    history: List[Dict[str, Any]] = []
    stop_reason = "max_epochs"
    epochs_completed = 0

    for epoch in range(epochs):
        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            components = calculate_loss()
            components["total_loss"].backward()
            return components["total_loss"]

        optimizer.step(closure)
        with torch.no_grad():
            components = calculate_loss()
            loss_value = float(components["total_loss"].item())
        if not np.isfinite(loss_value):
            raise FloatingPointError(f"Training produced non-finite loss: {loss_value}")
        epochs_completed = epoch + 1

        if epoch % log_every == 0 or epoch == epochs - 1:
            row: Dict[str, Any] = {"epoch": epoch, "loss": loss_value}
            for key, value in components.items():
                if key == "total_loss" or value.ndim != 0:
                    continue
                row[key] = float(value.item())
            row["phi"] = float(learned_phi(model).item())
            history.append(row)
            scalar_text = ", ".join(
                f"{key}={value:.6g}"
                for key, value in row.items()
                if key not in {"epoch", "phi"} and isinstance(value, float)
            )
            print(f"Epoch {epoch}: {scalar_text}")

        if early_stopper.update(loss_value):
            stop_reason = "early_stopping"
            print(f"Training stopped by early stopping at epoch {epoch}.")
            break
    return history, epochs_completed, stop_reason


_TRAJECTORY_LIST_FIELDS = {
    "trajectory_names",
    "subject_names",
    "replicate_names",
    "community_names",
    "times_list",
    "counts_list",
    "mask_list",
    "initial_relative_list",
}


def subset_study_data(data: Any, trajectory_indices: np.ndarray) -> Any:
    """Subset trajectory-aligned fields while preserving dataset metadata."""
    if not is_dataclass(data):
        raise TypeError("Loaded study data must be a dataclass instance")
    trajectory_indices = np.asarray(trajectory_indices, dtype=int)
    n_trajectories = len(data.times_list)
    if trajectory_indices.ndim != 1 or trajectory_indices.size == 0:
        raise ValueError("trajectory_indices must be a non-empty 1D array")
    if np.any(trajectory_indices < 0) or np.any(trajectory_indices >= n_trajectories):
        raise IndexError("trajectory_indices contains an out-of-range index")
    indices = trajectory_indices.tolist()
    updates: Dict[str, Any] = {}
    field_names = {field.name for field in fields(data)}
    for name in _TRAJECTORY_LIST_FIELDS & field_names:
        value = getattr(data, name)
        if len(value) != n_trajectories:
            raise RuntimeError(f"Trajectory field {name!r} is not aligned")
        updates[name] = [value[index] for index in indices]
    if "data_summary" in field_names:
        subset_times = [data.times_list[index] for index in indices]
        summary = dict(data.data_summary)
        summary.update(
            {
                "cv_subset": True,
                "n_trajectories": len(indices),
                "n_subjects": len(set(updates.get("subject_names", []))),
                "n_observations": int(sum(len(times) for times in subset_times)),
                "n_shooting_pairs": int(
                    sum(len(times) - 1 for times in subset_times
                )),
            }
        )
        updates["data_summary"] = summary
    return replace(data, **updates)


def build_grouped_cv_folds(
    cv_group_keys: List[Hashable],
    n_folds: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Split trajectory indices while keeping equal group keys together."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be at least 2, got {n_folds}")
    if not cv_group_keys:
        raise ValueError("cv_group_keys must not be empty")
    group_to_indices: Dict[Hashable, List[int]] = {}
    for trajectory_idx, key in enumerate(cv_group_keys):
        try:
            hash(key)
        except TypeError as exc:
            raise TypeError(f"CV group key at index {trajectory_idx} is unhashable") from exc
        group_to_indices.setdefault(key, []).append(trajectory_idx)
    unique_keys = list(group_to_indices)
    if len(unique_keys) < n_folds:
        raise ValueError(
            f"{n_folds}-fold CV requires at least {n_folds} groups, "
            f"got {len(unique_keys)}"
        )

    rng = np.random.default_rng(seed)
    validation_group_folds = np.array_split(
        rng.permutation(len(unique_keys)), n_folds
    )
    all_indices = np.arange(len(cv_group_keys), dtype=int)
    assignment_counts = np.zeros(len(cv_group_keys), dtype=int)
    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    for validation_group_indices in validation_group_folds:
        validation_indices = np.asarray(
            sorted(
                trajectory_idx
                for group_idx in validation_group_indices.tolist()
                for trajectory_idx in group_to_indices[unique_keys[int(group_idx)]]
            ),
            dtype=int,
        )
        is_validation = np.zeros(len(cv_group_keys), dtype=bool)
        is_validation[validation_indices] = True
        training_indices = np.asarray(all_indices[~is_validation], dtype=int)
        training_keys = {cv_group_keys[index] for index in training_indices}
        validation_keys = {cv_group_keys[index] for index in validation_indices}
        if training_keys & validation_keys:
            raise RuntimeError("A CV group was assigned to train and validation")
        assignment_counts[validation_indices] += 1
        folds.append((training_indices, validation_indices))
    if not np.all(assignment_counts == 1):
        raise RuntimeError("Every trajectory must appear in one validation fold")
    return folds


def validate_loaded_study_data(data: Any) -> None:
    n_trajectories = len(data.times_list)
    aligned_names = (
        "subject_names",
        "times_list",
        "counts_list",
        "mask_list",
        "initial_relative_list",
    )
    for name in aligned_names:
        if len(getattr(data, name)) != n_trajectories:
            raise RuntimeError(f"Loaded trajectory field {name!r} is not aligned")
    for trajectory_name, times, counts, mask, initial in zip(
        data.subject_names,
        data.times_list,
        data.counts_list,
        data.mask_list,
        data.initial_relative_list,
    ):
        if counts.shape != mask.shape or counts.shape != initial.shape:
            raise RuntimeError(f"Shape mismatch for trajectory {trajectory_name}")
        if len(times) != counts.shape[0] or len(times) < 2:
            raise RuntimeError(f"Invalid observations for trajectory {trajectory_name}")
        if not np.all(mask == mask[:1]):
            raise RuntimeError(f"Community mask changes for {trajectory_name}")
        if np.any(initial[~mask] != 0):
            raise RuntimeError(f"Inactive abundance is nonzero for {trajectory_name}")
        if not np.allclose(initial.sum(axis=1), 1.0):
            raise RuntimeError(f"Compositions do not sum to one for {trajectory_name}")


@dataclass(frozen=True)
class CvJobSpec:
    run_key: str
    candidate_idx: int
    fold_idx: int
    hyperparameters: Tuple[Tuple[str, float], ...]
    train_trajectory_indices: Tuple[int, ...]
    validation_trajectory_indices: Tuple[int, ...]

    def candidate(self) -> Dict[str, float]:
        return dict(self.hyperparameters)


def _fit_cv_job(
    data: Any,
    spec: CvJobSpec,
    outer_task: Dict[str, Any],
    seed: int,
    max_training_attempts: int,
    configure_worker: Callable[[], None],
    fit_model: Callable[..., Optional[FittedStudyModel]],
    evaluate_model: Callable[[FittedStudyModel, Any], Dict[str, Any]],
    is_underflow_error: Callable[[BaseException], bool],
) -> Dict[str, Any]:
    configure_worker()
    fold_number = spec.fold_idx + 1
    initial_fold_seed = seed + spec.fold_idx
    run_label = f"cv_candidate_{spec.candidate_idx}_fold_{fold_number}"
    train_data = subset_study_data(
        data, np.asarray(spec.train_trajectory_indices, dtype=int)
    )
    validation_data = subset_study_data(
        data, np.asarray(spec.validation_trajectory_indices, dtype=int)
    )
    fit_task = {**outer_task, **spec.candidate()}
    with open(os.devnull, "w", encoding="utf-8") as stdout_sink:
        with redirect_stdout(stdout_sink):
            fitted = fit_model(
                data=train_data,
                task=fit_task,
                initial_seed=initial_fold_seed,
                run_label=run_label,
            )

    if fitted is None:
        fold_result: Dict[str, Any] = {
            "fold": fold_number,
            "status": "underflow_failed",
            "failure_stage": "training",
            "initial_training_seed": initial_fold_seed,
            "attempted_training_seeds": list(
                range(initial_fold_seed, initial_fold_seed + max_training_attempts)
            ),
        }
    else:
        try:
            validation_metrics = evaluate_model(fitted, validation_data)
        except Exception as exc:
            if not is_underflow_error(exc):
                raise
            fold_result = {
                "fold": fold_number,
                "status": "underflow_failed",
                "failure_stage": "validation",
                "initial_training_seed": initial_fold_seed,
                "training_seed": fitted.training_seed,
                "validation_error_type": type(exc).__name__,
                "validation_error": str(exc),
            }
        else:
            fold_result = {
                "fold": fold_number,
                "status": "completed",
                "initial_training_seed": initial_fold_seed,
                "training_seed": fitted.training_seed,
                "learned_phi": float(learned_phi(fitted.model).item()),
                **validation_metrics,
            }
    return {
        "run_key": spec.run_key,
        "candidate_idx": spec.candidate_idx,
        "fold": fold_number,
        "hyperparameters": spec.candidate(),
        "status": fold_result["status"],
        "fold_result": fold_result,
    }


def cross_validate_hyperparameters(
    data: Any,
    cv_group_keys: List[Hashable],
    outer_task: Dict[str, Any],
    candidates: List[Dict[str, float]],
    fallback_hyperparameters: Dict[str, float],
    n_folds: int,
    seed: int,
    parallel_jobs: int,
    max_training_attempts: int,
    configure_worker: Callable[[], None],
    fit_model: Callable[..., Optional[FittedStudyModel]],
    evaluate_model: Callable[[FittedStudyModel, Any], Dict[str, Any]],
    is_underflow_error: Callable[[BaseException], bool],
) -> Tuple[
    Dict[str, float],
    Optional[float],
    str,
    List[Dict[str, Any]],
    List[Dict[str, Any]],
]:
    validate_loaded_study_data(data)
    if len(cv_group_keys) != len(data.times_list):
        raise ValueError("cv_group_keys must align one-to-one with trajectories")
    if not candidates:
        raise ValueError("CV candidate list must not be empty")
    canonical_candidates = [
        {key: float(value) for key, value in candidate.items()}
        for candidate in candidates
    ]
    candidate_keys = tuple(canonical_candidates[0])
    if any(tuple(candidate) != candidate_keys for candidate in canonical_candidates):
        raise ValueError("Every CV candidate must define the same ordered fields")
    canonical_fallback = {
        key: float(value) for key, value in fallback_hyperparameters.items()
    }
    if canonical_fallback not in canonical_candidates:
        raise ValueError("Fallback hyperparameters must be one configured candidate")

    folds = build_grouped_cv_folds(cv_group_keys, n_folds, seed)
    fold_summaries: List[Dict[str, Any]] = []
    for fold_idx, (_, validation_indices) in enumerate(folds):
        validation_list = validation_indices.tolist()
        fold_summaries.append(
            {
                "fold": fold_idx + 1,
                "n_validation_subject_groups": len(
                    {cv_group_keys[index] for index in validation_list}
                ),
                "n_validation_subjects": len(validation_list),
                "n_validation_pairs": int(
                    sum(len(data.times_list[index]) - 1 for index in validation_list)
                ),
                "n_validation_active_elements": int(
                    sum(
                        (len(data.times_list[index]) - 1)
                        * int(data.mask_list[index][0].sum())
                        for index in validation_list
                    )
                ),
            }
        )

    job_specs: List[CvJobSpec] = []
    for candidate_idx, candidate in enumerate(canonical_candidates, start=1):
        hyperparameters = tuple(candidate.items())
        for fold_idx, (train_indices, validation_indices) in enumerate(folds):
            job_specs.append(
                CvJobSpec(
                    run_key=f"candidate_{candidate_idx}_fold_{fold_idx + 1}",
                    candidate_idx=candidate_idx,
                    fold_idx=fold_idx,
                    hyperparameters=hyperparameters,
                    train_trajectory_indices=tuple(int(i) for i in train_indices),
                    validation_trajectory_indices=tuple(
                        int(i) for i in validation_indices
                    ),
                )
            )

    total_jobs = len(job_specs)
    print(
        f"CV scheduling | candidates={len(candidates)}, "
        f"folds={n_folds}, total_jobs={total_jobs}, parallel_jobs={parallel_jobs}"
    )
    records_by_key: Dict[str, Dict[str, Any]] = {}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        result_generator = Parallel(
            n_jobs=parallel_jobs,
            batch_size=1,
            pre_dispatch=max(parallel_jobs, 2 * parallel_jobs),
            return_as="generator_unordered",
        )(
            delayed(_fit_cv_job)(
                data=data,
                spec=spec,
                outer_task=outer_task,
                seed=seed,
                max_training_attempts=max_training_attempts,
                configure_worker=configure_worker,
                fit_model=fit_model,
                evaluate_model=evaluate_model,
                is_underflow_error=is_underflow_error,
            )
            for spec in job_specs
        )
        for completed_count, record in enumerate(result_generator, start=1):
            if record["run_key"] in records_by_key:
                raise RuntimeError(f"Duplicate completed CV job: {record['run_key']}")
            records_by_key[record["run_key"]] = record
            candidate_text = ", ".join(
                f"{key}={value:.6g}"
                for key, value in record["hyperparameters"].items()
            )
            print(
                f"CV progress {completed_count}/{total_jobs} | "
                f"candidate={record['candidate_idx']}/{len(candidates)}, "
                f"fold={record['fold']}/{n_folds}, {candidate_text}, "
                f"status={record['status']}"
            )

    expected_keys = {spec.run_key for spec in job_specs}
    if expected_keys != set(records_by_key):
        raise RuntimeError("Parallel CV returned an incomplete job set")

    candidate_results: List[Dict[str, Any]] = []
    successful: List[Dict[str, Any]] = []
    for candidate_idx, candidate in enumerate(canonical_candidates, start=1):
        fold_results = [
            records_by_key[f"candidate_{candidate_idx}_fold_{fold}"]["fold_result"]
            for fold in range(1, n_folds + 1)
        ]
        failed_folds = [
            result["fold"]
            for result in fold_results
            if result["status"] != "completed"
        ]
        pooled_score: Optional[float]
        if failed_folds:
            status = f"underflow_failed_fold_{failed_folds[0]}"
            pooled_score = None
        else:
            status = "completed"
            total_elements = sum(
                int(result["n_active_elements"]) for result in fold_results
            )
            if total_elements <= 0:
                raise RuntimeError("Completed CV candidate has no active elements")
            pooled_score = sum(
                float(result["nb_nll"]) * int(result["n_active_elements"])
                for result in fold_results
            ) / total_elements
        candidate_result = {
            "candidate_idx": candidate_idx,
            **candidate,
            "status": status,
            "folds": fold_results,
            "pooled_validation_nb_nll": pooled_score,
        }
        candidate_results.append(candidate_result)
        if pooled_score is not None:
            successful.append(candidate_result)

    if not successful:
        print(f"all CV candidates failed; using fallback {canonical_fallback}")
        return (
            canonical_fallback,
            None,
            "fallback_all_candidates_failed",
            candidate_results,
            fold_summaries,
        )
    best = min(successful, key=lambda result: result["pooled_validation_nb_nll"])
    selected = {key: float(best[key]) for key in candidate_keys}
    print(
        f"selected CV hyperparameters {selected} | "
        f"pooled_validation_nb_nll={best['pooled_validation_nb_nll']:.6g}"
    )
    return (
        selected,
        float(best["pooled_validation_nb_nll"]),
        "selected_by_cv",
        candidate_results,
        fold_summaries,
    )


def allocated_cpus_per_worker() -> int:
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus is not None:
        try:
            allocated = int(slurm_cpus)
        except ValueError as exc:
            raise ValueError(
                f"SLURM_CPUS_PER_TASK must be an integer, got {slurm_cpus!r}"
            ) from exc
    elif hasattr(os, "sched_getaffinity"):
        allocated = len(os.sched_getaffinity(0))
    else:
        allocated = int(os.cpu_count() or 1)
    if allocated < 1:
        raise RuntimeError(f"Allocated CPUs must be positive, got {allocated}")
    return allocated


def validate_parallel_resources(parallel_jobs: int) -> int:
    if parallel_jobs < 1:
        raise ValueError(f"parallel_jobs must be positive, got {parallel_jobs}")
    allocated = allocated_cpus_per_worker()
    if parallel_jobs > allocated:
        raise RuntimeError(
            f"parallel_jobs={parallel_jobs} exceeds allocated CPUs={allocated}"
        )
    return allocated


def validate_unique_parameter_grid(grids: Mapping[str, List[Any]]) -> None:
    invalid: Dict[str, str] = {}
    for name, values in grids.items():
        if not values:
            invalid[name] = "empty"
        elif len({(type(value), value) for value in values}) != len(values):
            invalid[name] = "contains duplicates"
    if invalid:
        raise RuntimeError(f"Invalid parameter grids: {invalid}")
