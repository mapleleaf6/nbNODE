"""Parallel sampling, refitting, and analysis for the nbNODE bootstrap."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import os
import sys
import time
import traceback

from joblib import Parallel, delayed, parallel_config
import numpy as np

from .. import artifacts
from .. import checkpoint as core_checkpoint
from .. import data as core_data
from .. import experiment as core_experiment
from .. import training as core_training
from . import analysis, common, sampling


def build_sampling_payload(context: common.BootstrapContext) -> Dict[str, Any]:
    config_payloads: List[Dict[str, Any]] = []
    pending_tasks: List[Tuple[int, int]] = []
    invalid_tasks: List[Tuple[int, int, str]] = []
    completed_by_config: List[int] = []
    completed_count = 0

    for config_idx, config in enumerate(common.build_source_configs(context)):
        bundle = common.load_source_bundle(context, config)
        plan = common.build_observation_plan(bundle.data)
        pending_seeds: List[int] = []
        config_completed_count = 0
        for bootstrap_seed in context.bootstrap_seeds():
            output_path = common.bootstrap_counts_path(
                context, config, bootstrap_seed
            )
            if not output_path.exists():
                pending_seeds.append(bootstrap_seed)
                continue
            try:
                common.load_counts_artifact(
                    context=context,
                    path=output_path,
                    expected_seed=bootstrap_seed,
                    expected_source_sha256=bundle.checkpoint_sha256,
                    expected_taxon_names=bundle.data.taxon_names,
                    canonical_data=bundle.data,
                    expected_sampling_phi=bundle.sampling_phi,
                )
            except Exception:
                invalid_tasks.append(
                    (config_idx, bootstrap_seed, traceback.format_exc())
                )
                continue
            completed_count += 1
            config_completed_count += 1

        config_payload: Dict[str, Any] = {
            "config": config,
            "source_checkpoint_sha256": bundle.checkpoint_sha256,
            "taxon_names": bundle.data.taxon_names,
            "canonical_data": bundle.data,
            "plan": plan,
            "source_sampling_phi": bundle.sampling_phi,
        }
        if pending_seeds:
            config_payload.update(
                {
                    "shoot_relative": sampling.predict_shoot_relative(bundle),
                    "observed_counts": common.flattened_counts(bundle.data),
                }
            )
        config_payloads.append(config_payload)
        completed_by_config.append(config_completed_count)
        pending_tasks.extend(
            (config_idx, bootstrap_seed) for bootstrap_seed in pending_seeds
        )

    return {
        "config_payloads": config_payloads,
        "pending_tasks": pending_tasks,
        "invalid_tasks": invalid_tasks,
        "completed_by_config": completed_by_config,
        "completed_count": completed_count,
        "total_count": len(common.build_bootstrap_tasks(context)),
    }


def run_one_sampling_task(
    context: common.BootstrapContext,
    config_payload: Dict[str, Any],
    bootstrap_seed: int,
) -> None:
    config: common.SourceConfig = config_payload["config"]
    counts, zero_depth_redraw_count = sampling.sample_counts(
        context=context,
        config=config,
        shoot_relative=config_payload["shoot_relative"],
        observed_counts=config_payload["observed_counts"],
        plan=config_payload["plan"],
        bootstrap_seed=bootstrap_seed,
        sampling_phi=config_payload["source_sampling_phi"],
    )
    fixed_count = int(config_payload["plan"].fixed_time_zero_mask.sum())
    endpoint_count = int(config_payload["plan"].sampled_endpoint_mask.sum())
    sampling.save_counts_artifact(
        context=context,
        config=config,
        counts=counts,
        bootstrap_seed=bootstrap_seed,
        source_checkpoint_sha256=config_payload["source_checkpoint_sha256"],
        taxon_names=config_payload["taxon_names"],
        zero_depth_redraw_count=zero_depth_redraw_count,
        fixed_time_zero_count=fixed_count,
        sampled_endpoint_count=endpoint_count,
        source_sampling_phi=config_payload["source_sampling_phi"],
    )
    common.load_counts_artifact(
        context=context,
        path=common.bootstrap_counts_path(context, config, bootstrap_seed),
        expected_seed=bootstrap_seed,
        expected_source_sha256=config_payload["source_checkpoint_sha256"],
        expected_taxon_names=config_payload["taxon_names"],
        canonical_data=config_payload["canonical_data"],
        expected_sampling_phi=config_payload["source_sampling_phi"],
    )
    print(
        f"saved {common.config_label(context, config)} | "
        f"bootstrap_seed={bootstrap_seed} | "
        f"zero_depth_redraws={zero_depth_redraw_count} | "
        f"fixed_time_zero={fixed_count} | sampled_endpoints={endpoint_count}"
    )


def load_counts_for_task(
    context: common.BootstrapContext,
    bundle: common.SourceBundle,
    task: common.BootstrapTask,
) -> common.CountsArtifact:
    return common.load_counts_artifact(
        context=context,
        path=common.bootstrap_counts_path(
            context, task.config, task.bootstrap_seed
        ),
        expected_seed=task.bootstrap_seed,
        expected_source_sha256=bundle.checkpoint_sha256,
        expected_taxon_names=bundle.data.taxon_names,
        canonical_data=bundle.data,
        expected_sampling_phi=bundle.sampling_phi,
    )


def build_pending_tasks(
    context: common.BootstrapContext,
) -> Tuple[List[common.BootstrapTask], Dict[str, Any]]:
    pending_tasks: List[common.BootstrapTask] = []
    completed_count = 0
    completed_by_config: Dict[common.SourceConfig, int] = {}
    unavailable_tasks: List[Tuple[common.BootstrapTask, str, str]] = []
    configs = common.build_source_configs(context)

    for config in configs:
        bundle = common.load_source_bundle(context, config)
        config_completed_count = 0
        for bootstrap_seed in context.bootstrap_seeds():
            task = common.BootstrapTask(
                config=config, bootstrap_seed=bootstrap_seed
            )
            try:
                counts_artifact = load_counts_for_task(context, bundle, task)
            except Exception:
                unavailable_tasks.append(
                    (task, "counts", traceback.format_exc())
                )
                continue
            checkpoint_path = common.bootstrap_checkpoint_path(
                context, config, bootstrap_seed
            )
            if not checkpoint_path.exists():
                pending_tasks.append(task)
                continue
            try:
                common.load_bootstrap_checkpoint(
                    context=context,
                    bundle=bundle,
                    bootstrap_seed=bootstrap_seed,
                    counts_artifact=counts_artifact,
                    prepared=bundle.prepared,
                )
            except Exception:
                unavailable_tasks.append(
                    (task, "checkpoint", traceback.format_exc())
                )
                continue
            completed_count += 1
            config_completed_count += 1
        completed_by_config[config] = config_completed_count

    return pending_tasks, {
        "source_configs": len(configs),
        "total": len(configs) * context.settings.bootstrap_count,
        "completed": completed_count,
        "pending": len(pending_tasks),
        "completed_by_config": completed_by_config,
        "unavailable_tasks": unavailable_tasks,
    }


def bootstrap_training_config(
    context: common.BootstrapContext,
    bundle: common.SourceBundle,
    actual_training_seed: int,
    bootstrap_seed: int,
    counts_artifact: common.CountsArtifact,
    final_phi: float,
) -> Dict[str, Any]:
    task = bundle.config.as_outer_task(context.adapter)
    training_config = dict(
        core_experiment.checkpoint_training_config(
            task=task,
            selected=bundle.selected_hyperparameters(),
            selection_status=bundle.selection_status,
            actual_seed=actual_training_seed,
            final_phi=final_phi,
            config=context.adapter.config,
            extras=context.adapter.checkpoint_training_extras(task),
        )
    )
    training_config.update(
        {
            "weight_selection": common.BOOTSTRAP_HYPERPARAMETER_POLICY,
            "experiment_name": context.bootstrap_experiment_name,
            "source_experiment_name": context.source_experiment_name,
            "source_model_dir": str(
                common.source_model_dir(context, bundle.config).resolve()
            ),
            "source_checkpoint": str(
                common.source_checkpoint_path(context, bundle.config).resolve()
            ),
            "source_checkpoint_sha256": bundle.checkpoint_sha256,
            "source_sampling_phi": bundle.sampling_phi,
            "bootstrap_mode": common.BOOTSTRAP_MODE,
            "bootstrap_seed": bootstrap_seed,
            "bootstrap_counts_path": str(counts_artifact.path.resolve()),
            "bootstrap_counts_sha256": counts_artifact.sha256,
            "zero_depth_redraw_count": counts_artifact.zero_depth_redraw_count,
            "fixed_time_zero_count": counts_artifact.fixed_time_zero_count,
            "sampled_endpoint_count": counts_artifact.sampled_endpoint_count,
            "initial_condition_policy": common.INITIAL_CONDITION_POLICY,
            "endpoint_sampling_policy": common.ENDPOINT_SAMPLING_POLICY,
            "zero_depth_redraw_policy": common.ZERO_DEPTH_REDRAW_POLICY,
        }
    )
    return training_config


def build_checkpoint(
    context: common.BootstrapContext,
    final_fit: Any,
    bundle: common.SourceBundle,
    bootstrap_seed: int,
    counts_artifact: common.CountsArtifact,
    elapsed_seconds: float,
) -> Dict[str, Any]:
    data = bundle.data
    model = final_fit.model
    final_phi = float(core_training.learned_phi(model).item())
    task = bundle.config.as_outer_task(context.adapter)
    return {
        "format_version": context.adapter.checkpoint_format_version,
        "experiment_name": context.bootstrap_experiment_name,
        "model_state_dict": model.state_dict(),
        "trajectory_state_dict": final_fit.trajectory.state_dict(),
        "model_config": core_checkpoint.build_model_config(
            data=data,
            fitted=final_fit,
            task=task,
            config=context.adapter.config,
            extras=context.adapter.model_config_extras(data, final_fit),
        ),
        "training_config": bootstrap_training_config(
            context=context,
            bundle=bundle,
            actual_training_seed=final_fit.training_seed,
            bootstrap_seed=bootstrap_seed,
            counts_artifact=counts_artifact,
            final_phi=final_phi,
        ),
        "hyperparameter_reuse": {
            "policy": common.BOOTSTRAP_HYPERPARAMETER_POLICY,
            "selected_hyperparameters": bundle.selected_hyperparameters(),
            "source_selection_status": bundle.selection_status,
            "source_best_validation_nb_nll": bundle.best_validation_nb_nll,
        },
        "data_reference": {
            "input_files": data.input_fingerprints,
            "taxon_names": data.taxon_names,
            "data_summary": data.data_summary,
            "bootstrap_counts": {
                "path": str(counts_artifact.path.resolve()),
                "sha256": counts_artifact.sha256,
            },
            "source_checkpoint_sha256": bundle.checkpoint_sha256,
            "bootstrap_counts_sha256": counts_artifact.sha256,
        },
        "training_outcome": {
            "attempt_number": final_fit.attempt_number,
            "epochs_completed": final_fit.epochs_completed,
            "stop_reason": final_fit.stop_reason,
            "elapsed_seconds": float(elapsed_seconds),
            "history": final_fit.history,
            "final_phi": final_phi,
        },
    }


def run_one_refit_task(
    context: common.BootstrapContext,
    bundle: common.SourceBundle,
    task: common.BootstrapTask,
) -> None:
    config = task.config
    bootstrap_seed = task.bootstrap_seed
    counts_artifact = load_counts_for_task(context, bundle, task)
    bootstrap_data = common.build_bootstrap_data(
        context=context,
        canonical_data=bundle.data,
        counts=counts_artifact.counts,
    )
    prepared = core_data.prepare_study_data(
        bootstrap_data, context.adapter.config
    )
    final_task = bundle.as_training_task(context.adapter)

    logger = None
    if context.adapter.config.save_logs:
        logger = artifacts.setup_logging(
            common.bootstrap_log_dir(context, config, bootstrap_seed)
        )
    try:
        start_time = time.time()
        print(
            f"{common.config_label(context, config)} | "
            f"bootstrap_seed={bootstrap_seed} | "
            f"observations={prepared.initial_relative.shape[0]} | "
            f"shooting_pairs={prepared.target_counts_next.shape[0]} | "
            f"taxa={prepared.initial_relative.shape[1]} | "
            f"zero_depth_redraws={counts_artifact.zero_depth_redraw_count} | "
            f"fixed_time_zero={counts_artifact.fixed_time_zero_count} | "
            f"sampled_endpoints={counts_artifact.sampled_endpoint_count} | "
            f"reused_dynamics_loss_weight="
            f"{bundle.selected_dynamics_loss_weight:g} | "
            f"reused_biomass_dynamics_weight="
            f"{bundle.selected_biomass_dynamics_weight:g}"
        )
        final_fit = core_experiment.fit_study_model(
            data=bootstrap_data,
            task=final_task,
            initial_seed=context.settings.training_seed,
            run_label=f"bootstrap_seed_{bootstrap_seed}_full_data_refit",
            config=context.adapter.config,
        )
        if final_fit is None:
            raise RuntimeError("Bootstrap full-data refit failed after all retries")
        elapsed_seconds = time.time() - start_time
        checkpoint = build_checkpoint(
            context=context,
            final_fit=final_fit,
            bundle=bundle,
            bootstrap_seed=bootstrap_seed,
            counts_artifact=counts_artifact,
            elapsed_seconds=elapsed_seconds,
        )
        output_path = common.bootstrap_checkpoint_path(
            context, config, bootstrap_seed
        )
        artifacts.atomic_torch_save(
            checkpoint,
            output_path,
            temporary_policy="unique_rank_tmp",
        )
        common.load_bootstrap_checkpoint(
            context=context,
            bundle=bundle,
            bootstrap_seed=bootstrap_seed,
            counts_artifact=counts_artifact,
            prepared=final_fit.prepared,
        )
        print(f"Finished in {elapsed_seconds:.2f}s")
    finally:
        if logger is not None:
            logger.close()


def validate_parallel_jobs(requested_parallel_jobs: int) -> int:
    if isinstance(requested_parallel_jobs, bool) or not isinstance(
        requested_parallel_jobs, int
    ):
        raise TypeError("parallel_jobs must be an integer")
    if requested_parallel_jobs <= 0:
        raise ValueError("parallel_jobs must be positive")
    allocated_text = os.environ.get("SLURM_CPUS_PER_TASK")
    if allocated_text is not None:
        try:
            allocated_cpus = int(allocated_text)
        except ValueError as exc:
            raise ValueError("SLURM_CPUS_PER_TASK must be an integer") from exc
        if requested_parallel_jobs > allocated_cpus:
            raise RuntimeError(
                f"parallel_jobs={requested_parallel_jobs} exceeds "
                f"SLURM_CPUS_PER_TASK={allocated_cpus}"
            )
    return requested_parallel_jobs


def run_parallel(
    delayed_tasks: Any,
    task_count: int,
    requested_jobs: int,
) -> List[Any]:
    if task_count == 0:
        return []
    active_jobs = min(requested_jobs, task_count)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(
            n_jobs=active_jobs,
            batch_size=1,
            pre_dispatch=max(active_jobs, 2 * active_jobs),
        )(delayed_tasks)


def run_sampling_worker(
    context: common.BootstrapContext,
    config_idx: int,
    config_payload: Dict[str, Any],
    bootstrap_seed: int,
) -> Tuple[int, int, str | None]:
    try:
        run_one_sampling_task(
            context, config_payload, bootstrap_seed
        )
        return config_idx, bootstrap_seed, None
    except Exception:
        return config_idx, bootstrap_seed, traceback.format_exc()


def run_sampling_stage(
    context: common.BootstrapContext, requested_jobs: int
) -> None:
    payload = build_sampling_payload(context)
    pending_tasks = payload["pending_tasks"]
    print(
        "Bootstrap sampling scan | "
        f"total={payload['total_count']} | "
        f"completed={payload['completed_count']} | "
        f"pending={len(pending_tasks)} | parallel_jobs={requested_jobs}"
    )
    for config_idx, bootstrap_seed, error in payload["invalid_tasks"]:
        config = payload["config_payloads"][config_idx]["config"]
        print(
            "Invalid existing counts artifact | "
            f"{common.config_label(context, config)} | "
            f"bootstrap_seed={bootstrap_seed}\n{error}",
            file=sys.stderr,
        )

    results = run_parallel(
        (
            delayed(run_sampling_worker)(
                context=context,
                config_idx=config_idx,
                config_payload=payload["config_payloads"][config_idx],
                bootstrap_seed=bootstrap_seed,
            )
            for config_idx, bootstrap_seed in pending_tasks
        ),
        task_count=len(pending_tasks),
        requested_jobs=requested_jobs,
    )
    completed_keys = {(config_idx, seed) for config_idx, seed, _ in results}
    if len(results) != len(pending_tasks) or len(completed_keys) != len(results):
        raise RuntimeError("Parallel bootstrap sampling returned incomplete tasks")
    execution_failed = [
        (config_idx, seed, error)
        for config_idx, seed, error in results
        if error is not None
    ]
    for config_idx, bootstrap_seed, error in execution_failed:
        config = payload["config_payloads"][config_idx]["config"]
        print(
            f"Bootstrap sampling failed | {common.config_label(context, config)} | "
            f"bootstrap_seed={bootstrap_seed}\n{error}",
            file=sys.stderr,
        )

    invalid_by_config = [0] * len(payload["config_payloads"])
    for config_idx, _, _ in payload["invalid_tasks"]:
        invalid_by_config[config_idx] += 1
    insufficient: List[str] = []
    for config_idx, config_payload in enumerate(payload["config_payloads"]):
        scheduled_count = sum(
            task_config_idx == config_idx
            for task_config_idx, _ in pending_tasks
        )
        failed_count = sum(
            task_config_idx == config_idx
            for task_config_idx, _, _ in execution_failed
        )
        successful_count = (
            payload["completed_by_config"][config_idx]
            + scheduled_count
            - failed_count
        )
        config = config_payload["config"]
        print(
            "Bootstrap sampling completeness | "
            f"{common.config_label(context, config)} | "
            f"successful={successful_count}/"
            f"{context.settings.bootstrap_count} | "
            f"failed_or_invalid={failed_count + invalid_by_config[config_idx]}"
        )
        if successful_count < context.settings.minimum_successful_bootstrap_count:
            insufficient.append(
                f"{common.config_label(context, config)}: "
                f"{successful_count}/{context.settings.bootstrap_count}"
            )
    if insufficient:
        raise RuntimeError(
            "Bootstrap samples did not meet the per-configuration minimum "
            f"of {context.settings.minimum_successful_bootstrap_count}: "
            + "; ".join(insufficient)
        )


_refit_bundle_cache: Dict[
    Tuple[str, common.SourceConfig], common.SourceBundle
] = {}


def run_refit_worker(
    context: common.BootstrapContext,
    task: common.BootstrapTask,
) -> Tuple[common.BootstrapTask, str | None]:
    try:
        core_experiment.configure_worker(context.adapter.config)
        cache_key = (
            str(Path(context.adapter.checkpoint_root).resolve()),
            task.config,
        )
        if cache_key not in _refit_bundle_cache:
            _refit_bundle_cache[cache_key] = common.load_source_bundle(
                context, task.config
            )
        run_one_refit_task(
            context, _refit_bundle_cache[cache_key], task
        )
        return task, None
    except Exception:
        return task, traceback.format_exc()


def run_refit_stage(
    context: common.BootstrapContext, requested_jobs: int
) -> None:
    pending_tasks, stats = build_pending_tasks(context)
    print(
        "Bootstrap refit scan | "
        f"source_configs={stats['source_configs']} | total={stats['total']} | "
        f"completed={stats['completed']} | pending={stats['pending']} | "
        f"parallel_jobs={requested_jobs}"
    )
    for task, artifact_type, error in stats["unavailable_tasks"]:
        print(
            f"Bootstrap {artifact_type} artifact is unavailable | "
            f"{common.config_label(context, task.config)} | "
            f"bootstrap_seed={task.bootstrap_seed}\n{error}",
            file=sys.stderr,
        )

    results = run_parallel(
        (
            delayed(run_refit_worker)(
                context, task
            )
            for task in pending_tasks
        ),
        task_count=len(pending_tasks),
        requested_jobs=requested_jobs,
    )
    completed_keys = {
        (task.config, task.bootstrap_seed) for task, _ in results
    }
    if len(results) != len(pending_tasks) or len(completed_keys) != len(results):
        raise RuntimeError("Parallel bootstrap refit returned incomplete tasks")
    execution_failed_tasks = [
        task for task, error in results if error is not None
    ]
    for task, error in results:
        if error is not None:
            print(
                f"Bootstrap refit failed | "
                f"{common.config_label(context, task.config)} | "
                f"bootstrap_seed={task.bootstrap_seed}\n{error}",
                file=sys.stderr,
            )

    unavailable_tasks = [task for task, _, _ in stats["unavailable_tasks"]]
    insufficient: List[str] = []
    for config in common.build_source_configs(context):
        scheduled_count = sum(task.config == config for task in pending_tasks)
        execution_failure_count = sum(
            task.config == config for task in execution_failed_tasks
        )
        unavailable_count = sum(
            task.config == config for task in unavailable_tasks
        )
        successful_count = (
            stats["completed_by_config"][config]
            + scheduled_count
            - execution_failure_count
        )
        print(
            "Bootstrap refit completeness | "
            f"{common.config_label(context, config)} | "
            f"successful={successful_count}/"
            f"{context.settings.bootstrap_count} | "
            f"failed_or_unavailable="
            f"{execution_failure_count + unavailable_count}"
        )
        if successful_count < context.settings.minimum_successful_bootstrap_count:
            insufficient.append(
                f"{common.config_label(context, config)}: "
                f"{successful_count}/{context.settings.bootstrap_count}"
            )
    if insufficient:
        raise RuntimeError(
            "Bootstrap refits did not meet the per-configuration minimum "
            f"of {context.settings.minimum_successful_bootstrap_count}: "
            + "; ".join(insufficient)
        )


def run_analysis_worker(
    context: common.BootstrapContext,
    config: common.SourceConfig,
) -> Tuple[common.SourceConfig, str | None]:
    try:
        analysis.collect_or_validate_ci(
            context, common.load_source_bundle(context, config)
        )
        return config, None
    except Exception:
        return config, traceback.format_exc()


def run_analysis_stage(
    context: common.BootstrapContext, requested_jobs: int
) -> None:
    configs = common.build_source_configs(context)
    results = run_parallel(
        (
            delayed(run_analysis_worker)(context, config)
            for config in configs
        ),
        task_count=len(configs),
        requested_jobs=requested_jobs,
    )
    completed_configs = {config for config, _ in results}
    if len(results) != len(configs) or len(completed_configs) != len(results):
        raise RuntimeError("Parallel bootstrap analysis returned incomplete tasks")
    failures = [(config, error) for config, error in results if error is not None]
    for config, error in failures:
        print(
            f"Bootstrap analysis failed | "
            f"{common.config_label(context, config)}:\n{error}",
            file=sys.stderr,
        )
    print(
        "Bootstrap CI and significance collection finished | "
        f"source_configs={len(configs)} | total_failures={len(failures)}"
    )
    if failures:
        raise RuntimeError(
            f"{len(failures)} bootstrap analysis configurations failed"
        )


def run_pipeline(
    adapter: common.BootstrapAdapter,
    parallel_jobs: Optional[int] = None,
) -> None:
    """Run sampling, refitting, CI, and significance with one adapter."""
    context = common.BootstrapContext.from_adapter(adapter)
    common.validate_runtime_contract(context)
    requested_jobs = validate_parallel_jobs(
        int(adapter.bootstrap_config.bootstrap_parallel_jobs)
        if parallel_jobs is None
        else parallel_jobs
    )
    print(
        "Bootstrap pipeline resources | "
        f"parallel_jobs={requested_jobs} | numerical_threads_per_worker=1"
    )
    run_sampling_stage(context, requested_jobs)
    run_refit_stage(context, requested_jobs)
    run_analysis_stage(context, requested_jobs)
