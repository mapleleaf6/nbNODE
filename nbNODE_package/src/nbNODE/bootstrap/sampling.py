"""Parametric NB2 sampling for the nbNODE shooting bootstrap."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from .. import artifacts
from .. import model as core_model
from . import common


def predict_shoot_relative(bundle: common.SourceBundle) -> np.ndarray:
    """Reconstruct every observed endpoint with the fitted one-step model."""
    prepared = bundle.prepared
    with torch.no_grad():
        latent_relative = bundle.trajectory()
        step = core_model.one_step_forward(
            model=bundle.model,
            latent_relative=latent_relative,
            shooting_pairs=prepared.shooting_pairs,
        )
        shoot_relative = latent_relative.index_copy(
            0,
            prepared.shooting_pairs.end_idx,
            step.predicted_relative,
        )

    result = shoot_relative.detach().cpu().numpy().astype(np.float64, copy=True)
    active_mask = common.flattened_mask(bundle.data)
    if result.shape != active_mask.shape:
        raise RuntimeError(
            f"Shoot prediction shape {result.shape} does not match mask "
            f"{active_mask.shape}"
        )
    if not np.all(np.isfinite(result)) or np.any(result < 0.0):
        raise RuntimeError("Shoot relative predictions are invalid")
    if np.any(result[~active_mask] != 0.0):
        raise RuntimeError("Shoot predictions must be zero for inactive taxa")
    if not np.allclose(
        np.sum(np.where(active_mask, result, 0.0), axis=1),
        1.0,
        rtol=1e-6,
        atol=1e-7,
    ):
        raise RuntimeError("Shoot predictions do not sum to one on active taxa")
    return result


def sample_active_row(
    relative: np.ndarray,
    observed_counts: np.ndarray,
    active_mask: np.ndarray,
    sampling_phi: float,
    rng: np.random.Generator,
    max_sampling_redraws_per_row: int,
) -> Tuple[np.ndarray, int]:
    """Sample one endpoint using the established independent-taxon NB2 law."""
    active_indices = np.flatnonzero(active_mask)
    if active_indices.size == 0:
        raise ValueError("Every observation must have at least one active taxon")
    active_relative = np.asarray(relative[active_indices], dtype=np.float64)
    if not np.all(np.isfinite(active_relative)) or np.any(active_relative <= 0.0):
        raise ValueError("Active shoot predictions must be finite and positive")
    active_relative = active_relative / active_relative.sum()

    observed_depth = float(np.sum(observed_counts[active_indices]))
    if not np.isfinite(observed_depth) or observed_depth <= 0.0:
        raise ValueError("Observed active read depth must be positive")
    if not np.isfinite(sampling_phi) or sampling_phi <= 0.0:
        raise ValueError("sampling_phi must be finite and positive")
    mean = observed_depth * active_relative
    kappa = 1.0 / sampling_phi
    probability = kappa / (kappa + mean)
    if (
        not np.all(np.isfinite(probability))
        or np.any(probability <= 0.0)
        or np.any(probability > 1.0)
    ):
        raise RuntimeError("Derived negative-binomial probabilities are invalid")

    zero_depth_redraw_count = 0
    while True:
        active_counts = np.asarray(
            rng.negative_binomial(n=kappa, p=probability), dtype=np.int64
        )
        if int(active_counts.sum()) > 0:
            break
        zero_depth_redraw_count += 1
        if zero_depth_redraw_count > max_sampling_redraws_per_row:
            raise RuntimeError("Exceeded the zero-depth redraw limit")

    generated = np.zeros(relative.shape, dtype=np.int64)
    generated[active_indices] = active_counts
    return generated, zero_depth_redraw_count


def sample_counts(
    context: common.BootstrapContext,
    config: common.SourceConfig,
    shoot_relative: np.ndarray,
    observed_counts: np.ndarray,
    plan: common.ObservationPlan,
    bootstrap_seed: int,
    sampling_phi: float,
) -> Tuple[np.ndarray, int]:
    """Generate one bootstrap count matrix in deterministic row order."""
    common.validate_bootstrap_seed(context, bootstrap_seed)
    if (
        shoot_relative.shape != observed_counts.shape
        or shoot_relative.shape != plan.active_mask.shape
    ):
        raise ValueError("Shoot relative, observed counts, and mask shapes differ")

    # One generator per bootstrap seed, followed by stable ascending row order,
    # is a persisted reproducibility contract.
    rng = np.random.default_rng(bootstrap_seed)
    generated = np.zeros(shoot_relative.shape, dtype=np.int64)
    canonical_active_counts = np.where(plan.active_mask, observed_counts, 0)
    generated[plan.fixed_time_zero_mask] = canonical_active_counts[
        plan.fixed_time_zero_mask
    ]
    total_zero_depth_redraw_count = 0
    for row_idx in np.flatnonzero(plan.sampled_endpoint_mask):
        generated[row_idx], redraw_count = sample_active_row(
            relative=shoot_relative[row_idx],
            observed_counts=observed_counts[row_idx],
            active_mask=plan.active_mask[row_idx],
            sampling_phi=sampling_phi,
            rng=rng,
            max_sampling_redraws_per_row=(
                context.settings.max_sampling_redraws_per_row
            ),
        )
        total_zero_depth_redraw_count += redraw_count
    generated = common.validate_bootstrap_counts(
        counts=generated,
        plan=plan,
        owner=common.bootstrap_counts_path(context, config, bootstrap_seed),
        canonical_counts=observed_counts,
    )
    return generated, total_zero_depth_redraw_count


def save_counts_artifact(
    context: common.BootstrapContext,
    config: common.SourceConfig,
    counts: np.ndarray,
    bootstrap_seed: int,
    source_checkpoint_sha256: str,
    taxon_names: List[str],
    zero_depth_redraw_count: int,
    fixed_time_zero_count: int,
    sampled_endpoint_count: int,
    source_sampling_phi: float,
) -> None:
    artifacts.atomic_savez_compressed(
        common.bootstrap_counts_path(context, config, bootstrap_seed),
        format_version=np.asarray(common.COUNTS_FORMAT_VERSION, dtype=np.int64),
        counts=counts,
        bootstrap_seed=np.asarray(bootstrap_seed, dtype=np.int64),
        source_checkpoint_sha256=np.asarray(source_checkpoint_sha256),
        taxon_names=np.asarray(taxon_names),
        sample_count=np.asarray(counts.shape[0], dtype=np.int64),
        zero_depth_redraw_count=np.asarray(
            zero_depth_redraw_count, dtype=np.int64
        ),
        fixed_time_zero_count=np.asarray(fixed_time_zero_count, dtype=np.int64),
        sampled_endpoint_count=np.asarray(sampled_endpoint_count, dtype=np.int64),
        sampling_mode=np.asarray(common.BOOTSTRAP_MODE),
        initial_condition_policy=np.asarray(common.INITIAL_CONDITION_POLICY),
        endpoint_sampling_policy=np.asarray(common.ENDPOINT_SAMPLING_POLICY),
        zero_depth_redraw_policy=np.asarray(common.ZERO_DEPTH_REDRAW_POLICY),
        source_sampling_phi=np.asarray(source_sampling_phi, dtype=float),
    )
