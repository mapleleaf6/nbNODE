"""Run nbNODE on the Vazquez_Baeza dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from nbNODE import checkpoint, experiment, load_study_data, training

from . import config as project_config


script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
data_root = project_dir / "data_input"

id_column = "sampleID"
metadata_columns = ["sampleID", "community", "subject", "replicate", "time"]
trajectory_key_columns = ["subject", "replicate"]
cv_group_columns = ["subject"]


dataset_key = "Vazquez_Baeza"


class VazquezBaezaAdapter:
    config = project_config.experiment_config
    bootstrap_config = project_config.bootstrap_config
    experiment_name = "nbNODE"
    checkpoint_root = project_dir / "results" / "checkpoints" / experiment_name
    log_root = project_dir / "logs" / experiment_name
    checkpoint_filename = "checkpoint.pt"
    checkpoint_format_version = checkpoint.CHECKPOINT_FORMAT_VERSION
    dataset_keys = (dataset_key,)

    def _validate_dataset_key(self, key: str) -> None:
        if key != dataset_key:
            raise ValueError(f"Unknown dataset: {key!r}")

    def validate_contract(self) -> None:
        parameter_groups = {
            "dynamics_loss_weights": self.config.dynamics_loss_weights,
            "biomass_dynamics_weights": self.config.biomass_dynamics_weights,
        }
        for name, values in parameter_groups.items():
            if not values or len(set(values)) != len(values):
                raise RuntimeError(f"{name} is empty or contains duplicates")

        if self.config.dynamics_loss_type != "dirichlet":
            raise ValueError(
                "The real-data nbNODE experiment requires dirichlet loss"
            )

    def outer_task_fields(self, key: str) -> Dict[str, Any]:
        self._validate_dataset_key(key)
        return {}

    def dataset_dir(self, key: str) -> Path:
        self._validate_dataset_key(key)
        return data_root

    def result_variant_dir(self, key: str, dynamics_loss_type: str) -> Path:
        self._validate_dataset_key(key)
        if dynamics_loss_type != self.config.dynamics_loss_type:
            raise ValueError(f"Unsupported dynamics loss: {dynamics_loss_type!r}")
        return self.checkpoint_root

    def build_tasks(self) -> List[Dict[str, Any]]:
        key = dataset_key
        task = {
            "dataset_key": key,
            **self.outer_task_fields(key),
            "dynamics_loss_type": self.config.dynamics_loss_type,
            "lambda_ridge": self.config.lambda_ridge,
            "bnn_layers": self.config.bnn_layers,
        }
        result_dir = self.result_variant_dir(key, task["dynamics_loss_type"])
        checkpoint_path = result_dir / self.checkpoint_filename
        if checkpoint_path.exists():
            experiment.validate_existing_checkpoint_compatibility(
                self, task, checkpoint_path
            )
            return []
        return [
            {
                **task,
                "result_dir": result_dir,
                "checkpoint_path": checkpoint_path,
            }
        ]

    def load_study_data_for_key(self, key: str) -> experiment.LoadedStudyData:
        current_data_dir = self.dataset_dir(key)
        count_path = current_data_dir / "counts.tsv"
        metadata_path = current_data_dir / "metadata.tsv"
        for path in (count_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required input file not found: {path}")
        counts_by_taxon = pd.read_csv(count_path, sep="\t", index_col=0)
        metadata = pd.read_csv(
            metadata_path, sep="\t",
            dtype={id_column: str, "subject": str, "replicate": str},
        )
        if counts_by_taxon.index.name != "taxon":
            raise ValueError("counts.tsv must use 'taxon' as its first column")
        if list(metadata.columns) != metadata_columns:
            raise ValueError(f"metadata.tsv columns must be {metadata_columns}")
        if counts_by_taxon.columns.astype(str).tolist() != metadata[id_column].astype(str).tolist():
            raise ValueError("counts.tsv sample order differs from metadata.tsv")
        data = load_study_data(
            count=counts_by_taxon.T.rename_axis("sample_id").reset_index(),
            metadata=metadata.rename(columns={id_column: "sample_id"}),
            count_pseudocount=self.config.count_pseudocount,
        )
        if any("-" in taxon for taxon in data.taxon_names):
            raise ValueError("Taxon names must not contain the community delimiter '-'")
        if data.data_summary["n_subjects"] < self.config.cv_folds:
            raise ValueError("Cross-validation folds exceed the subject count")
        for times in data.times_list:
            if times[0] != 0 or not np.equal(times, np.floor(times)).all():
                raise ValueError("Trajectory times must start at zero and use whole days")
        globally_active = np.any(np.stack([mask[0] for mask in data.mask_list]), axis=0)
        if not globally_active.all():
            raise ValueError("Each taxon must be active in at least one trajectory")
        for input_name, path in (("count", count_path), ("metadata", metadata_path)):
            data.input_fingerprints[input_name]["path"] = str(path)
        data.data_summary.update({
            "dataset_key": key,
            "source_metadata_columns": list(metadata_columns),
            "observation_times_source": "metadata.tsv:time",
            "community_by_trajectory": {
                name: community.split("-")
                for name, community in zip(data.trajectory_names, data.community_names)
            },
            "external_biomass_available": False,
            "latent_biomass_scale": "uncalibrated_model_internal_units",
            "n_replicates": len(data.replicate_names),
        })
        return data

    def dataset_label(self, key: str) -> str:
        self._validate_dataset_key(key)
        return key

    def checkpoint_training_extras(
        self,
        task: Dict[str, Any],
    ) -> Dict[str, Any]:
        dataset_key = str(task["dataset_key"])
        self._validate_dataset_key(dataset_key)
        return {
            "dataset_key": dataset_key,
            "trajectory_key_columns": list(trajectory_key_columns),
            "cv_group_columns": list(cv_group_columns),
            "metadata_columns": list(metadata_columns),
            "real_observation_times": "metadata.tsv:time",
            "external_biomass_available": False,
            "zero_day_relative_role": "first_observation_within_replicate",
        }

    def model_config_extras(
        self,
        data: Any,
        fitted: Any,
    ) -> Dict[str, Any]:
        del fitted
        return {
            "external_biomass_reference": "absent",
            "latent_biomass_scale": (
                data.data_summary["latent_biomass_scale"]
            ),
        }

    def data_log_messages(self, data: Any) -> List[str]:
        return []


adapter = VazquezBaezaAdapter()


def main() -> None:
    experiment.validate_contract(adapter)
    training.validate_parallel_resources(adapter.config.cv_parallel_jobs)
    experiment.configure_worker(adapter.config)
    tasks = adapter.build_tasks()
    if not tasks:
        print("Compatible checkpoint exists; skipped.", flush=True)
        return
    task, = tasks
    label = adapter.dataset_label(task["dataset_key"])
    print(f"Starting {label}", flush=True)
    experiment.run_one_task(adapter, task)
    print(f"Completed {label}", flush=True)


if __name__ == "__main__":
    main()
