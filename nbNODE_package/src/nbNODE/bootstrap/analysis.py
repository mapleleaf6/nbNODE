"""Normal confidence intervals and edge significance for nbNODE bootstrap fits."""

from __future__ import annotations

from pathlib import Path
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Tuple
import csv
import os
import sys
import traceback

import numpy as np

from .. import artifacts
from .. import data as core_data
from . import common


CSV_FIELDS = [
    "recipient_species",
    "source_species",
    "source_interaction",
    "normal_ci_lower",
    "normal_ci_upper",
    "normal_significant",
    "normal_direction",
    "pair_supported",
]

MATRIX_KEYS = [
    "A_source",
    "A_bootstrap_se",
    "A_normal_ci_lower",
    "A_normal_ci_upper",
]


# Recognized only to discard these fields from previously saved artifacts.
_LEGACY_CI_KEYS = frozenset({
    "A_bootstrap_mean", "A_percentile_ci_lower", "A_percentile_ci_upper",
})


def load_ci_artifact(
    context: common.BootstrapContext,
    path: Path,
    expected_a_representation: Optional[str] = None,
    expected_source_sha256: Optional[str] = None,
    expected_taxon_names: Optional[List[str]] = None,
    expected_selected_hyperparameters: Optional[Mapping[str, float]] = None,
    expected_source_sampling_phi: Optional[float] = None,
) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Bootstrap CI artifact not found: {path}")
    required_keys = set(MATRIX_KEYS) | {
        "format_version",
        "normal_ci_z",
        "alpha",
        "bootstrap_seeds",
        "bootstrap_count",
        "planned_bootstrap_count",
        "minimum_bootstrap_count",
        "failed_bootstrap_seeds",
        "A_representation",
        "taxon_names",
        "source_checkpoint_sha256",
        "source_selected_dynamics_loss_weight",
        "source_selected_biomass_dynamics_weight",
        "source_sampling_phi",
        "bootstrap_hyperparameter_policy",
    }
    try:
        with np.load(path, allow_pickle=False) as result:
            saved_keys = set(result.files) - _LEGACY_CI_KEYS
            if saved_keys not in (required_keys, required_keys | {"pair_supported"}):
                raise ValueError(
                    f"expected arrays {sorted(required_keys)} with optional "
                    f"pair_supported, got "
                    f"{sorted(result.files)}"
                )
            payload: Dict[str, Any] = {
                key: np.asarray(result[key]).copy() for key in saved_keys
            }
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Invalid bootstrap CI artifact {path}: {exc}") from exc

    settings = context.settings
    format_version = int(payload["format_version"].item())
    saved_alpha = float(payload["alpha"].item())
    saved_count = int(payload["bootstrap_count"].item())
    planned_count = int(payload["planned_bootstrap_count"].item())
    minimum_count = int(payload["minimum_bootstrap_count"].item())
    saved_z = float(payload["normal_ci_z"].item())
    saved_seeds = np.asarray(payload["bootstrap_seeds"], dtype=np.int64)
    failed_seeds = np.asarray(payload["failed_bootstrap_seeds"], dtype=np.int64)
    saved_representation = str(payload["A_representation"].item())
    if saved_representation == "sparse_A":
        saved_representation = common.POST_ESTIMATION_TRANSFORMATION
    saved_source_sha256 = str(payload["source_checkpoint_sha256"].item())
    taxon_names = np.asarray(payload["taxon_names"]).astype(str).tolist()

    if not artifacts.values_match(saved_alpha, settings.alpha):
        raise ValueError(f"{path} has alpha={saved_alpha}; expected {settings.alpha}")
    if planned_count != settings.bootstrap_count:
        raise ValueError(f"{path} has an unexpected planned bootstrap count")
    if minimum_count != settings.minimum_successful_bootstrap_count:
        raise ValueError(f"{path} has an unexpected minimum bootstrap count")
    if not minimum_count <= saved_count <= planned_count:
        raise ValueError(f"{path} has an invalid successful bootstrap count")
    if saved_seeds.shape != (saved_count,):
        raise ValueError(f"{path} bootstrap seed count does not match metadata")
    if saved_seeds.size > 1 and np.any(np.diff(saved_seeds) <= 0):
        raise ValueError(f"{path} successful bootstrap seeds are not sorted/unique")
    if failed_seeds.size > 1 and np.any(np.diff(failed_seeds) <= 0):
        raise ValueError(f"{path} failed bootstrap seeds are not sorted/unique")
    planned_seeds = np.asarray(list(context.bootstrap_seeds()), dtype=np.int64)
    if not np.array_equal(
        failed_seeds, np.setdiff1d(planned_seeds, saved_seeds, assume_unique=True)
    ):
        raise ValueError(f"{path} failed bootstrap seeds are inconsistent")
    if not np.array_equal(np.union1d(saved_seeds, failed_seeds), planned_seeds):
        raise ValueError(f"{path} bootstrap seeds do not cover the planned set")

    common.validate_a_representation(saved_representation)
    if (
        expected_a_representation is not None
        and saved_representation != expected_a_representation
    ):
        raise ValueError(f"{path} has the wrong A representation")
    if not np.isfinite(saved_z) or saved_z <= 0.0:
        raise ValueError(f"{path} has invalid normal CI z={saved_z}")
    if (
        expected_source_sha256 is not None
        and saved_source_sha256 != expected_source_sha256
    ):
        raise ValueError(f"{path} source checkpoint hash does not match")
    if expected_taxon_names is not None and taxon_names != expected_taxon_names:
        raise ValueError(f"{path} taxon ordering does not match")
    if not taxon_names or len(set(taxon_names)) != len(taxon_names):
        raise ValueError(f"{path} has invalid taxon names")

    matrices = [np.asarray(payload[key], dtype=float) for key in MATRIX_KEYS]
    expected_shape = (len(taxon_names), len(taxon_names))
    if any(matrix.shape != expected_shape for matrix in matrices):
        raise ValueError(f"{path} CI matrices do not all have shape {expected_shape}")
    if "pair_supported" in payload:
        support = payload["pair_supported"]
        if (
            support.dtype != np.bool_
            or support.shape != expected_shape
            or not np.array_equal(support, support.T)
        ):
            raise ValueError(
                f"{path} pair_supported must be a symmetric boolean matrix "
                f"of shape {expected_shape}"
            )
    if not all(np.all(np.isfinite(matrix)) for matrix in matrices):
        raise ValueError(f"{path} CI matrices contain nonfinite values")
    if np.any(matrices[2] > matrices[3]):
        raise ValueError(f"{path} contains reversed CI bounds")
    if np.any(matrices[1] < 0.0):
        raise ValueError(f"{path} contains negative bootstrap standard errors")

    selected_dynamics = float(
        payload["source_selected_dynamics_loss_weight"].item()
    )
    selected_biomass = float(
        payload["source_selected_biomass_dynamics_weight"].item()
    )
    source_sampling_phi = float(payload["source_sampling_phi"].item())
    saved_policy = str(payload["bootstrap_hyperparameter_policy"].item())
    if selected_dynamics not in settings.dynamics_loss_weights:
        raise ValueError(f"{path} has an invalid selected dynamics weight")
    if selected_biomass not in settings.biomass_dynamics_weights:
        raise ValueError(f"{path} has an invalid selected biomass weight")
    if saved_policy != common.BOOTSTRAP_HYPERPARAMETER_POLICY:
        raise ValueError(f"{path} has an invalid hyperparameter policy")
    if not np.isfinite(source_sampling_phi) or not (
        settings.phi_lower_bound
        <= source_sampling_phi
        <= settings.phi_upper_bound
    ):
        raise ValueError(f"{path} has invalid source phi")
    if expected_selected_hyperparameters is not None:
        expected_selected = {
            key: float(value)
            for key, value in expected_selected_hyperparameters.items()
        }
        actual_selected = {
            "dynamics_loss_weight": selected_dynamics,
            "biomass_dynamics_weight": selected_biomass,
        }
        if not artifacts.values_match(actual_selected, expected_selected):
            raise ValueError(f"{path} selected hyperparameters do not match")
    if (
        expected_source_sampling_phi is not None
        and not artifacts.values_match(
            source_sampling_phi, expected_source_sampling_phi
        )
    ):
        raise ValueError(f"{path} source phi does not match")

    for key, matrix in zip(MATRIX_KEYS, matrices):
        payload[key] = matrix
    payload.update(
        {
            "format_version": format_version,
            "alpha": saved_alpha,
            "bootstrap_count": saved_count,
            "planned_bootstrap_count": planned_count,
            "minimum_bootstrap_count": minimum_count,
            "normal_ci_z": saved_z,
            "bootstrap_seeds": saved_seeds,
            "failed_bootstrap_seeds": failed_seeds,
            "A_representation": saved_representation,
            "taxon_names": taxon_names,
            "source_checkpoint_sha256": saved_source_sha256,
            "source_selected_dynamics_loss_weight": selected_dynamics,
            "source_selected_biomass_dynamics_weight": selected_biomass,
            "source_sampling_phi": source_sampling_phi,
            "bootstrap_hyperparameter_policy": saved_policy,
        }
    )
    return payload


def load_available_interactions(
    context: common.BootstrapContext,
    bundle: common.SourceBundle,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    config = bundle.config
    source_interactions = common.constrained_A_from_checkpoint(
        context, bundle.checkpoint
    )
    bootstrap_interactions: List[np.ndarray] = []
    successful_seeds: List[int] = []
    failed_seeds: List[int] = []

    for bootstrap_seed in context.bootstrap_seeds():
        try:
            counts_artifact = common.load_counts_artifact(
                context=context,
                path=common.bootstrap_counts_path(context, config, bootstrap_seed),
                expected_seed=bootstrap_seed,
                expected_source_sha256=bundle.checkpoint_sha256,
                expected_taxon_names=bundle.data.taxon_names,
                canonical_data=bundle.data,
                expected_sampling_phi=bundle.sampling_phi,
            )
            checkpoint = common.load_bootstrap_checkpoint(
                context=context,
                bundle=bundle,
                bootstrap_seed=bootstrap_seed,
                counts_artifact=counts_artifact,
                prepared=bundle.prepared,
            )
        except Exception:
            failed_seeds.append(bootstrap_seed)
            print(
                "Bootstrap replicate is unavailable and will be excluded from "
                f"the CI | {common.config_label(context, config)} | "
                f"bootstrap_seed={bootstrap_seed}\n{traceback.format_exc()}",
                file=sys.stderr,
            )
            continue
        successful_seeds.append(bootstrap_seed)
        bootstrap_interactions.append(
            common.constrained_A_from_checkpoint(context, checkpoint)
        )

    successful_count = len(successful_seeds)
    if successful_count < context.settings.minimum_successful_bootstrap_count:
        raise RuntimeError(
            f"Only {successful_count}/{context.settings.bootstrap_count} valid "
            f"bootstrap replicates for {common.config_label(context, config)}; "
            f"failed seeds: {failed_seeds}"
        )
    stacked = np.stack(bootstrap_interactions, axis=0)
    expected_shape = (
        successful_count,
        source_interactions.shape[0],
        source_interactions.shape[1],
    )
    if stacked.shape != expected_shape or not np.all(np.isfinite(stacked)):
        raise RuntimeError("Bootstrap interaction stack is invalid")
    return (
        source_interactions,
        stacked,
        np.asarray(successful_seeds, dtype=np.int64),
        np.asarray(failed_seeds, dtype=np.int64),
    )


def calculate_ci(
    context: common.BootstrapContext,
    source_interactions: np.ndarray,
    bootstrap_interactions: np.ndarray,
    a_representation: str,
    *,
    source_data: Optional[core_data.LoadedStudyData] = None,
) -> Dict[str, Any]:
    """Calculate CI and report source pair support for either representation.

    SourceBundle callers supply its original data; resampled counts never
    redefine pair support. Matrix-only raw-A calls return numerical results
    without a support annotation because their source data are unavailable.
    """
    pair_supported = (
        core_data.pair_support_from_data(source_data)
        if source_data is not None else None
    )
    return _calculate_ci(
        context, source_interactions, bootstrap_interactions,
        a_representation, pair_supported,
    )


def _calculate_ci(
    context: common.BootstrapContext,
    source_interactions: np.ndarray,
    bootstrap_interactions: np.ndarray,
    a_representation: str,
    pair_supported: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Use the same source support for raw/transformed outputs and all replicates."""
    common.validate_a_representation(a_representation)
    successful_count = int(bootstrap_interactions.shape[0])
    if not (
        context.settings.minimum_successful_bootstrap_count
        <= successful_count
        <= context.settings.bootstrap_count
    ):
        raise ValueError("Bootstrap CI received an invalid replicate count")
    if (
        a_representation == common.POST_ESTIMATION_TRANSFORMATION
        and pair_supported is None
    ):
        raise ValueError(
            "post_estimation_transformation CI requires source_data (LoadedStudyData)"
        )
    if (
        pair_supported is not None
        and pair_supported.shape != np.shape(source_interactions)
    ):
        raise ValueError("Source pair support does not match the interaction matrix")
    source_represented = common.represent_A(
        source_interactions, a_representation, pair_support_mask=pair_supported
    )
    bootstrap_represented = np.stack(
        [
            common.represent_A(
                interactions, a_representation, pair_support_mask=pair_supported
            )
            for interactions in bootstrap_interactions
        ],
        axis=0,
    )
    if bootstrap_represented.shape != (
        successful_count,
        *source_represented.shape,
    ):
        raise RuntimeError("Represented bootstrap stack has an invalid shape")

    bootstrap_se = np.std(bootstrap_represented, axis=0, ddof=1)
    normal_ci_z = float(
        NormalDist().inv_cdf(1.0 - context.settings.alpha / 2.0)
    )
    normal_lower = source_represented - normal_ci_z * bootstrap_se
    normal_upper = source_represented + normal_ci_z * bootstrap_se
    matrices = [
        source_represented,
        bootstrap_se,
        normal_lower,
        normal_upper,
    ]
    if not all(
        matrix.shape == source_represented.shape and np.all(np.isfinite(matrix))
        for matrix in matrices
    ):
        raise RuntimeError("Calculated CI matrices are invalid")
    if np.any(normal_lower > normal_upper):
        raise RuntimeError("Calculated CI bounds are reversed")
    ci = {
        "A_source": matrices[0],
        "A_bootstrap_se": matrices[1],
        "normal_ci_z": normal_ci_z,
        "A_normal_ci_lower": matrices[2],
        "A_normal_ci_upper": matrices[3],
    }
    if pair_supported is not None:
        ci["pair_supported"] = pair_supported.copy()
    return ci


def save_ci(
    context: common.BootstrapContext,
    ci: Dict[str, Any],
    bundle: common.SourceBundle,
    a_representation: str,
    successful_seeds: np.ndarray,
    failed_seeds: np.ndarray,
) -> None:
    output_path = common.ci_output_path(
        context, bundle.config, a_representation
    )
    pair_supported = ci.get("pair_supported")
    if pair_supported is None:
        pair_supported = core_data.pair_support_from_data(bundle.data)
    artifacts.atomic_savez_compressed(
        output_path,
        format_version=np.asarray(
            common.ci_format_version(a_representation), dtype=np.int64
        ),
        A_source=ci["A_source"],
        A_bootstrap_se=ci["A_bootstrap_se"],
        normal_ci_z=np.asarray(ci["normal_ci_z"], dtype=float),
        A_normal_ci_lower=ci["A_normal_ci_lower"],
        A_normal_ci_upper=ci["A_normal_ci_upper"],
        pair_supported=pair_supported,
        alpha=np.asarray(context.settings.alpha, dtype=float),
        bootstrap_seeds=successful_seeds,
        bootstrap_count=np.asarray(successful_seeds.size, dtype=np.int64),
        planned_bootstrap_count=np.asarray(
            context.settings.bootstrap_count, dtype=np.int64
        ),
        minimum_bootstrap_count=np.asarray(
            context.settings.minimum_successful_bootstrap_count, dtype=np.int64
        ),
        failed_bootstrap_seeds=failed_seeds,
        A_representation=np.asarray(a_representation),
        taxon_names=np.asarray(bundle.data.taxon_names),
        source_checkpoint_sha256=np.asarray(bundle.checkpoint_sha256),
        source_selected_dynamics_loss_weight=np.asarray(
            bundle.selected_dynamics_loss_weight, dtype=float
        ),
        source_selected_biomass_dynamics_weight=np.asarray(
            bundle.selected_biomass_dynamics_weight, dtype=float
        ),
        source_sampling_phi=np.asarray(bundle.sampling_phi, dtype=float),
        bootstrap_hyperparameter_policy=np.asarray(
            common.BOOTSTRAP_HYPERPARAMETER_POLICY
        ),
    )
    load_ci_artifact(
        context=context,
        path=output_path,
        expected_a_representation=a_representation,
        expected_source_sha256=bundle.checkpoint_sha256,
        expected_taxon_names=bundle.data.taxon_names,
        expected_selected_hyperparameters=bundle.selected_hyperparameters(),
        expected_source_sampling_phi=bundle.sampling_phi,
    )
    print("Saved bootstrap CI")


def collect_or_validate_ci(
    context: common.BootstrapContext, bundle: common.SourceBundle
) -> None:
    pair_supported = core_data.pair_support_from_data(bundle.data)
    pending_representations: List[str] = []
    for a_representation in common.A_REPRESENTATION_VALUES:
        output_path = common.ci_output_path(
            context, bundle.config, a_representation
        )
        if output_path.exists():
            ci = load_ci_artifact(
                context=context,
                path=output_path,
                expected_a_representation=a_representation,
                expected_source_sha256=bundle.checkpoint_sha256,
                expected_taxon_names=bundle.data.taxon_names,
                expected_selected_hyperparameters=bundle.selected_hyperparameters(),
                expected_source_sampling_phi=bundle.sampling_phi,
            )
            with np.load(output_path, allow_pickle=False) as saved:
                has_legacy_fields = bool(_LEGACY_CI_KEYS.intersection(saved.files))
            if has_legacy_fields or not np.array_equal(
                ci.get("pair_supported"), pair_supported
            ):
                ci["pair_supported"] = pair_supported
                artifacts.atomic_savez_compressed(output_path, **ci)
            print(f"Bootstrap CI is already complete | representation={a_representation}")
        else:
            pending_representations.append(a_representation)

    if pending_representations:
        (
            source_interactions,
            bootstrap_interactions,
            successful_seeds,
            failed_seeds,
        ) = load_available_interactions(context, bundle)
        for a_representation in pending_representations:
            save_ci(
                context=context,
                ci=_calculate_ci(
                    context,
                    source_interactions,
                    bootstrap_interactions,
                    a_representation,
                    pair_supported,
                ),
                bundle=bundle,
                a_representation=a_representation,
                successful_seeds=successful_seeds,
                failed_seeds=failed_seeds,
            )
        print(
            "Bootstrap fixed weights | "
            f"{common.config_label(context, bundle.config)} | "
            f"successful={successful_seeds.size}/"
            f"{context.settings.bootstrap_count} | "
            f"failed_seeds={failed_seeds.tolist()} | "
            f"dynamics_loss_weight={bundle.selected_dynamics_loss_weight:g} | "
            f"biomass_dynamics_weight={bundle.selected_biomass_dynamics_weight:g}"
        )

    for a_representation in common.A_REPRESENTATION_VALUES:
        write_significance_csv(
            context=context,
            ci_path=common.ci_output_path(
                context, bundle.config, a_representation
            ),
            output_path=common.significance_output_path(
                context, bundle.config, a_representation
            ),
            expected_a_representation=a_representation,
            expected_source_sha256=bundle.checkpoint_sha256,
            expected_taxon_names=bundle.data.taxon_names,
            expected_selected_hyperparameters=bundle.selected_hyperparameters(),
            expected_source_sampling_phi=bundle.sampling_phi,
        )


def interval_significance(lower: float, upper: float) -> Tuple[bool, str]:
    if lower > 0.0:
        return True, "positive"
    if upper < 0.0:
        return True, "negative"
    return False, "none"


def significance_rows(ci: Dict[str, Any]) -> List[Dict[str, Any]]:
    taxa = ci["taxon_names"]
    source_matrix = ci["A_source"]
    normal_lower = ci["A_normal_ci_lower"]
    normal_upper = ci["A_normal_ci_upper"]
    pair_supported = ci.get("pair_supported")
    rows: List[Dict[str, Any]] = []
    for recipient_idx, recipient in enumerate(taxa):
        for source_idx, source_name in enumerate(taxa):
            if recipient_idx == source_idx:
                continue
            normal_significant, normal_direction = interval_significance(
                float(normal_lower[recipient_idx, source_idx]),
                float(normal_upper[recipient_idx, source_idx]),
            )
            rows.append(
                {
                    "recipient_species": recipient,
                    "source_species": source_name,
                    "source_interaction": float(
                        source_matrix[recipient_idx, source_idx]
                    ),
                    "normal_ci_lower": float(
                        normal_lower[recipient_idx, source_idx]
                    ),
                    "normal_ci_upper": float(
                        normal_upper[recipient_idx, source_idx]
                    ),
                    "normal_significant": normal_significant,
                    "normal_direction": normal_direction,
                    "pair_supported": (
                        bool(pair_supported[recipient_idx, source_idx])
                        if pair_supported is not None else None
                    ),
                }
            )
    return rows


def validate_significance_csv(path: Path, expected_row_count: int) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Significance CSV not found: {path}")
    with open(path, newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        if reader.fieldnames != CSV_FIELDS:
            raise ValueError(f"{path} has unexpected CSV columns")
        rows = list(reader)
    if len(rows) != expected_row_count:
        raise ValueError(
            f"{path} has {len(rows)} rows; expected {expected_row_count}"
        )


def write_significance_csv(
    context: common.BootstrapContext,
    ci_path: Path,
    output_path: Path,
    expected_a_representation: Optional[str] = None,
    expected_source_sha256: Optional[str] = None,
    expected_taxon_names: Optional[List[str]] = None,
    expected_selected_hyperparameters: Optional[Mapping[str, float]] = None,
    expected_source_sampling_phi: Optional[float] = None,
) -> None:
    ci = load_ci_artifact(
        context=context,
        path=ci_path,
        expected_a_representation=expected_a_representation,
        expected_source_sha256=expected_source_sha256,
        expected_taxon_names=expected_taxon_names,
        expected_selected_hyperparameters=expected_selected_hyperparameters,
        expected_source_sampling_phi=expected_source_sampling_phi,
    )
    rows = significance_rows(ci)
    # Refresh both representations so existing CSVs receive pair_supported
    # and all reported values remain aligned with the loaded CI.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = artifacts.unique_temporary_path(output_path)
    try:
        with open(temporary_path, "w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    validate_significance_csv(output_path, len(rows))
    print("Saved bootstrap edge significance")
