"""Dataset-neutral in-memory data contracts and tensor preparation."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np
import pandas as pd
import torch

from .config_schema import ExperimentConfig
from . import model


@dataclass
class LoadedStudyData:
    """Canonical trajectory data produced by a dataset-specific loader.

    Every list is aligned by trajectory. Dataset entry points choose their
    input sources and may use the shared table loader or construct this object for
    another dataset contract; the shared package owns subsequent preparation.
    """

    taxon_names: List[str]
    trajectory_names: List[str]
    subject_names: List[str]
    replicate_names: List[str]
    community_names: List[str]
    times_list: List[np.ndarray]
    counts_list: List[np.ndarray]
    mask_list: List[np.ndarray]
    initial_relative_list: List[np.ndarray]
    input_fingerprints: Dict[str, Dict[str, str]]
    data_summary: Dict[str, Any]


def masked_counts_to_composition(
    counts: np.ndarray,
    active_mask: np.ndarray,
    pseudocount: float,
) -> np.ndarray:
    """Convert counts to compositions without adding mass to inactive taxa."""

    counts = np.asarray(counts, dtype=float)
    active_mask = np.asarray(active_mask, dtype=bool)
    if counts.shape != active_mask.shape:
        raise ValueError("counts and active_mask must have identical shapes")
    if pseudocount < 0 or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Counts or pseudocount are invalid")
    if np.any(active_mask.sum(axis=1) == 0):
        raise ValueError("Every observation must have at least one active taxon")
    adjusted = np.where(active_mask, counts + pseudocount, 0.0)
    denominator = adjusted.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0):
        raise ValueError("Active taxa have zero total adjusted reads")
    return adjusted / denominator


def load_study_data(
    count: pd.DataFrame,
    metadata: pd.DataFrame,
    count_pseudocount: float = 0.5,
) -> LoadedStudyData:
    """Align count and metadata tables by sample ID and build trajectories.

    Metadata contains sample_id, community, subject, time, and optionally
    replicate. Replicates form separate trajectories within each subject.
    Input DataFrames and their indices are left unchanged.
    """

    if not isinstance(count, pd.DataFrame) or not isinstance(metadata, pd.DataFrame):
        raise TypeError("count and metadata must be pandas DataFrames")
    metadata_columns = ["sample_id", "community", "subject", "time"]
    has_replicates = "replicate" in metadata.columns
    if has_replicates:
        metadata_columns.insert(2, "replicate")
    if not metadata.columns.is_unique or set(metadata.columns) != set(metadata_columns):
        raise ValueError(
            "metadata columns must be sample_id, community, subject, time, "
            "with optional replicate; "
            f"got {list(metadata.columns)}"
        )
    if (
        not count.columns.is_unique
        or len(count.columns) < 2
        or count.columns[0] != "sample_id"
    ):
        raise ValueError("count must begin with 'sample_id' and contain unique taxa columns")
    if len(count) != len(metadata):
        raise ValueError("count and metadata row counts differ")
    if len(metadata) == 0:
        raise ValueError("nbNODE input tables must not be empty")

    count = count.reset_index(drop=True).copy()
    metadata = metadata.loc[:, metadata_columns].reset_index(drop=True).copy()
    if count["sample_id"].isna().any() or metadata.isna().any().any():
        raise ValueError("nbNODE input tables contain missing required values")
    count["sample_id"] = count["sample_id"].astype(str)
    for column in metadata_columns:
        if column != "time":
            metadata[column] = metadata[column].astype(str)
            if metadata[column].str.strip().eq("").any():
                raise ValueError(f"metadata {column!r} must not be empty")
    if count["sample_id"].str.strip().eq("").any():
        raise ValueError("count sample_id must not be empty")
    if count["sample_id"].duplicated().any() or metadata["sample_id"].duplicated().any():
        raise ValueError("sample IDs must be unique in count and metadata")
    if set(count["sample_id"]) != set(metadata["sample_id"]):
        raise ValueError("count and metadata sample IDs differ")
    count = count.set_index("sample_id").loc[metadata["sample_id"].tolist()].reset_index()

    taxon_names = [str(column) for column in count.columns[1:]]
    if len(set(taxon_names)) != len(taxon_names) or any(
        not name for name in taxon_names
    ):
        raise ValueError("count taxon names must be nonempty and unique")
    metadata["time"] = pd.to_numeric(metadata["time"], errors="raise").astype(float)
    count_values = count.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(metadata["time"].to_numpy(dtype=float)).all():
        raise ValueError("metadata contains non-finite times")
    if not np.isfinite(count_values).all() or np.any(count_values < 0):
        raise ValueError("count contains invalid reads")
    if not np.equal(count_values, np.floor(count_values)).all():
        raise ValueError("count contains non-integer reads")

    trajectory_columns = ["subject", "replicate"] if has_replicates else ["subject"]
    duplicate_times = metadata.duplicated(trajectory_columns + ["time"], keep=False)
    if duplicate_times.any():
        rows = metadata.loc[
            duplicate_times, trajectory_columns + ["time", "sample_id"]
        ]
        raise ValueError(
            "a trajectory contains duplicate times:\n" + rows.to_string(index=False)
        )

    trajectory_names: List[str] = []
    subject_names: List[str] = []
    replicate_names: List[str] = []
    community_names: List[str] = []
    times_list: List[np.ndarray] = []
    counts_list: List[np.ndarray] = []
    mask_list: List[np.ndarray] = []
    initial_relative_list: List[np.ndarray] = []
    inactive_reads_ignored = 0

    group_by = trajectory_columns if has_replicates else "subject"
    for _, group in metadata.groupby(group_by, sort=False, observed=True):
        group = group.sort_values("time", kind="stable")
        subject_name = group.iloc[0]["subject"]
        replicate_name = group.iloc[0]["replicate"] if has_replicates else ""
        trajectory_name = (
            json.dumps([subject_name, replicate_name], ensure_ascii=False)
            if has_replicates else subject_name
        )
        times = group["time"].to_numpy(dtype=float)
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError(
                f"trajectory {trajectory_name!r} must have at least two increasing times"
            )
        if group["community"].nunique(dropna=False) != 1:
            raise ValueError(f"trajectory {trajectory_name!r} changes community")

        community = group.iloc[0]["community"]
        members = community.split("-")
        if len(members) != len(set(members)):
            raise ValueError(f"community contains duplicate taxa: {community!r}")
        unknown_taxa = sorted(set(members).difference(taxon_names))
        if unknown_taxa:
            raise ValueError(f"community contains unknown taxa: {unknown_taxa}")
        member_set = set(members)
        active_taxa = np.asarray(
            [taxon in member_set for taxon in taxon_names], dtype=bool
        )

        row_indices = group.index.to_numpy(dtype=int)
        trajectory_counts = count_values[row_indices]
        observation_mask = np.broadcast_to(
            active_taxa, trajectory_counts.shape
        ).copy()
        inactive_reads_ignored += int(trajectory_counts[~observation_mask].sum())
        if np.any(np.sum(trajectory_counts * observation_mask, axis=1) <= 0):
            raise ValueError(f"trajectory {trajectory_name!r} has zero active-taxon reads")
        initial_relative = masked_counts_to_composition(
            trajectory_counts, observation_mask, count_pseudocount
        )

        trajectory_names.append(trajectory_name)
        subject_names.append(subject_name)
        replicate_names.append(replicate_name)
        community_names.append(community)
        times_list.append(times)
        counts_list.append(trajectory_counts)
        mask_list.append(observation_mask)
        initial_relative_list.append(initial_relative)

    count = pd.DataFrame(count_values, columns=taxon_names)
    count.insert(0, "sample_id", metadata["sample_id"].to_numpy())
    input_fingerprints = {
        name: {
            "sha256": sha256(
                table.to_csv(
                    index=False, float_format="%.17g", lineterminator="\n"
                ).encode("utf-8")
            ).hexdigest()
        }
        for name, table in (("count", count), ("metadata", metadata))
    }
    data_summary = {
        "metadata_columns": metadata_columns,
        "trajectory_key_columns": trajectory_columns,
        "cv_group_columns": ["subject"],
        "within_trajectory_sort_column": "time",
        "observation_times_source": "metadata:time",
        "observation_times_by_trajectory": [times.tolist() for times in times_list],
        "inactive_taxa_policy": "masked_from_model_and_losses",
        "inactive_reads_ignored": inactive_reads_ignored,
        "n_input_rows": int(len(metadata)),
        "n_trajectories": len(trajectory_names),
        "n_subjects": len(set(subject_names)),
        "n_observations": int(sum(len(times) for times in times_list)),
        "n_shooting_pairs": int(sum(len(times) - 1 for times in times_list)),
    }
    return LoadedStudyData(
        taxon_names=taxon_names,
        trajectory_names=trajectory_names,
        subject_names=subject_names,
        replicate_names=replicate_names,
        community_names=community_names,
        times_list=times_list,
        counts_list=counts_list,
        mask_list=mask_list,
        initial_relative_list=initial_relative_list,
        input_fingerprints=input_fingerprints,
        data_summary=data_summary,
    )


def load_nbnode_csv_study(
    data_root: Union[str, Path],
    count_pseudocount: float = 0.5,
) -> LoadedStudyData:
    """Read count.csv and metadata.csv through the shared DataFrame loader."""

    data_root = Path(data_root)
    paths = {name: data_root / f"{name}.csv" for name in ("count", "metadata")}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"required nbNODE input file not found: {path}")
    data = load_study_data(
        count=pd.read_csv(paths["count"], dtype={"sample_id": str}),
        metadata=pd.read_csv(
            paths["metadata"],
            dtype={name: str for name in ("sample_id", "community", "subject", "replicate")},
        ),
        count_pseudocount=count_pseudocount,
    )
    for name, path in paths.items():
        data.input_fingerprints[name]["path"] = str(path)
    return data


def prepare_study_data(
    data: LoadedStudyData,
    config: ExperimentConfig,
) -> model.PreparedStudyData:
    """Flatten trajectories and construct consecutive shooting pairs.

    Physical observation times remain unchanged.  The model integrates each
    pair over local time ``[0, 1]`` and multiplies its right-hand side by the
    corresponding physical duration.
    """

    if not data.trajectory_names:
        raise RuntimeError("No trajectories were loaded")
    initial_parts: List[np.ndarray] = []
    count_parts: List[np.ndarray] = []
    mask_parts: List[np.ndarray] = []
    pair_begin_idx: List[int] = []
    pair_end_idx: List[int] = []
    pair_begin_time: List[float] = []
    pair_end_time: List[float] = []
    offset = 0
    for times, counts, mask, initial_relative in zip(
        data.times_list,
        data.counts_list,
        data.mask_list,
        data.initial_relative_list,
    ):
        if counts.shape != mask.shape or counts.shape != initial_relative.shape:
            raise RuntimeError("Counts, mask, and initialization shapes do not match")
        if len(times) != counts.shape[0] or np.any(np.diff(times) <= 0):
            raise RuntimeError("Trajectory times must be aligned and increasing")
        if not np.all(mask == mask[:1]):
            raise RuntimeError("A trajectory mask must remain constant")
        if not np.allclose(initial_relative.sum(axis=1), 1.0):
            raise RuntimeError("Masked relative initializations must sum to one")
        initial_parts.append(initial_relative)
        count_parts.append(counts)
        mask_parts.append(mask)
        pair_begin_idx.extend((offset + np.arange(len(times) - 1)).tolist())
        pair_end_idx.extend((offset + np.arange(1, len(times))).tolist())
        pair_begin_time.extend(times[:-1].tolist())
        pair_end_time.extend(times[1:].tolist())
        offset += len(times)

    initial_relative = np.concatenate(initial_parts, axis=0)
    counts = np.concatenate(count_parts, axis=0)
    observation_mask_np = np.concatenate(mask_parts, axis=0)
    end_index_np = np.asarray(pair_end_idx, dtype=int)
    runtime_device = model.device
    observation_mask = torch.tensor(
        observation_mask_np, dtype=torch.bool, device=runtime_device
    )
    shooting_pairs = model.ShootingPairBatch(
        begin_time=torch.tensor(
            pair_begin_time, dtype=torch.float32, device=runtime_device
        ),
        end_time=torch.tensor(
            pair_end_time, dtype=torch.float32, device=runtime_device
        ),
        begin_idx=torch.tensor(
            pair_begin_idx, dtype=torch.long, device=runtime_device
        ),
        end_idx=torch.tensor(
            pair_end_idx, dtype=torch.long, device=runtime_device
        ),
        active_mask=torch.tensor(
            observation_mask_np[end_index_np],
            dtype=torch.bool,
            device=runtime_device,
        ),
    )
    return model.PreparedStudyData(
        initial_relative=np.ascontiguousarray(initial_relative, dtype=np.float32),
        observation_mask=observation_mask,
        target_counts_next=torch.tensor(
            counts[end_index_np], dtype=torch.float32, device=runtime_device
        ),
        shooting_pairs=shooting_pairs,
    )


def validate_loaded_study_data(data: Any) -> None:
    """Expose the shared trajectory validator from the training layer."""

    # Imported lazily so the data contract remains importable while the
    # training module imports it for type annotations and CV subsetting.
    from .training import validate_loaded_study_data as _validate

    _validate(data)


def flattened_counts(data: LoadedStudyData) -> np.ndarray:
    return np.concatenate(data.counts_list, axis=0)


def flattened_mask(data: LoadedStudyData) -> np.ndarray:
    return np.concatenate(data.mask_list, axis=0).astype(bool, copy=False)


def pair_support_from_data(data: LoadedStudyData) -> np.ndarray:
    """Return coactivity within individual source trajectories.

    A pair is supported when both taxa are active in at least one complete
    (subject, replicate) trajectory. Replicates are never pooled. Activity is
    defined by the loaded community mask, not by nonzero observed counts.
    """
    n_taxa = len(data.taxon_names)
    n_trajectories = len(data.mask_list)
    aligned_lengths = {
        len(data.trajectory_names),
        len(data.subject_names),
        len(data.replicate_names),
        n_trajectories,
    }
    if n_taxa < 2 or n_trajectories == 0 or aligned_lengths != {n_trajectories}:
        raise ValueError("Trajectory metadata and activity masks are not aligned")
    trajectory_keys = list(zip(data.subject_names, data.replicate_names))
    if len(set(trajectory_keys)) != n_trajectories:
        raise ValueError("Each (subject, replicate) must identify one trajectory")

    support = np.zeros((n_taxa, n_taxa), dtype=bool)
    for trajectory_key, mask in zip(trajectory_keys, data.mask_list):
        active_mask = np.asarray(mask)
        if (
            active_mask.dtype != np.bool_
            or active_mask.ndim != 2
            or active_mask.shape[0] == 0
            or active_mask.shape[1] != n_taxa
        ):
            raise ValueError(
                f"Trajectory {trajectory_key!r} has an invalid boolean activity mask"
            )
        if not np.all(active_mask == active_mask[:1]):
            raise ValueError(
                f"Trajectory {trajectory_key!r} changes its activity mask over time"
            )
        active = active_mask[0]
        support |= active[:, None] & active[None, :]

    return support
