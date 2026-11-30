from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from nbNODE import checkpoint, experiment, load_study_data, training

from . import config as project_config


script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
data_root = project_dir / "data_input"

id_column = "sample_id"
metadata_columns = ["sample_id", "community", "replicate", "subject", "time"]
trajectory_key_columns = ["subject", "replicate"]
cv_group_columns = ["subject"]


class SulaimanAdapter:
    config = project_config.experiment_config
    bootstrap_config = project_config.bootstrap_config
    experiment_name = "nbNODE"
    checkpoint_root = project_dir / "results" / "checkpoints" / experiment_name
    log_root = project_dir / "logs" / experiment_name
    checkpoint_filename = "checkpoint.pt"
    checkpoint_format_version = checkpoint.CHECKPOINT_FORMAT_VERSION
    dataset_keys = ("DSM27147", "MS001", "MS008", "MS014")

    def _validate_dataset_key(self, dataset_key: str) -> None:
        if dataset_key not in self.dataset_keys:
            raise ValueError(f"Unknown Sulaiman C. difficile dataset: {dataset_key!r}")

    def validate_contract(self) -> None:
        if not self.dataset_keys or len(set(self.dataset_keys)) != len(self.dataset_keys):
            raise RuntimeError("Sulaiman dataset keys are empty or duplicated")
        for name, values in (
            ("dynamics_loss_weights", self.config.dynamics_loss_weights),
            ("biomass_dynamics_weights", self.config.biomass_dynamics_weights),
        ):
            if not values or len(set(values)) != len(values):
                raise RuntimeError(f"{name} is empty or contains duplicates")
        if self.config.dynamics_loss_type != "dirichlet":
            raise ValueError("The real-data nbNODE experiment requires dirichlet loss")

    def outer_task_fields(self, dataset_key: str) -> Dict[str, Any]:
        self._validate_dataset_key(dataset_key)
        return {}

    def result_variant_dir(
        self, dataset_key: str, dynamics_loss_type: str
    ) -> Path:
        del dynamics_loss_type
        self._validate_dataset_key(dataset_key)
        return self.checkpoint_root / dataset_key

    def build_tasks(self, dataset_key: str) -> List[Dict[str, Any]]:
        task = {
            "dataset_key": dataset_key,
            "dynamics_loss_type": self.config.dynamics_loss_type,
            "lambda_ridge": self.config.lambda_ridge,
            "bnn_layers": self.config.bnn_layers,
        }
        result_dir = self.result_variant_dir(dataset_key, task["dynamics_loss_type"])
        checkpoint_path = result_dir / self.checkpoint_filename
        if checkpoint_path.exists():
            experiment.validate_existing_checkpoint_compatibility(
                self, task, checkpoint_path
            )
            return []
        return [{**task, "result_dir": result_dir, "checkpoint_path": checkpoint_path}]

    def load_study_data_for_key(self, dataset_key: str) -> experiment.LoadedStudyData:
        self._validate_dataset_key(dataset_key)
        dataset_dir = data_root / dataset_key
        count_path = dataset_dir / "count.csv"
        metadata_path = dataset_dir / "metadata.csv"
        count = pd.read_csv(count_path)
        metadata = pd.read_csv(metadata_path)
        if list(metadata.columns) != metadata_columns:
            raise ValueError(f"metadata.csv columns must be {metadata_columns}")
        if not count[id_column].astype(str).equals(metadata[id_column].astype(str)):
            raise ValueError("count.csv sample order differs from metadata.csv")

        data = load_study_data(
            count=count, metadata=metadata,
            count_pseudocount=self.config.count_pseudocount,
        )
        for name, times in zip(data.trajectory_names, data.times_list):
            if times[0] != 0.0:
                raise ValueError(
                    f"Trajectory {name!r} must begin at time 0, got {times[0]:g}"
                )
        if data.data_summary["inactive_reads_ignored"]:
            raise ValueError(f"Dataset {dataset_key!r} has inactive-taxon reads")
        return data

    def dataset_label(self, dataset_key: str) -> str:
        self._validate_dataset_key(dataset_key)
        return f"dataset={dataset_key}"

    def checkpoint_training_extras(self, task: Dict[str, Any]) -> Dict[str, Any]:
        del task
        return {
            "trajectory_key_columns": list(trajectory_key_columns),
            "cv_group_columns": list(cv_group_columns),
            "metadata_columns": list(metadata_columns),
        }

    def model_config_extras(self, data: Any, fitted: Any) -> Dict[str, Any]:
        del data, fitted
        return {}

    def data_log_messages(self, data: Any) -> List[str]:
        return []


adapter = SulaimanAdapter()


def main() -> None:
    dataset_key = os.environ.get("NBNODE_DATASET")
    if not dataset_key:
        raise ValueError(
            "Set NBNODE_DATASET to one of: " + ", ".join(adapter.dataset_keys)
        )
    adapter._validate_dataset_key(dataset_key)
    experiment.validate_contract(adapter)
    training.validate_parallel_resources(adapter.config.cv_parallel_jobs)
    experiment.configure_worker(adapter.config)
    tasks = adapter.build_tasks(dataset_key=dataset_key)
    if not tasks:
        print(f"{dataset_key}: compatible checkpoint exists; skipped.", flush=True)
        return
    task, = tasks
    label = adapter.dataset_label(task["dataset_key"])
    print(f"Starting {label}", flush=True)
    experiment.run_one_task(adapter, task)
    print(f"Completed {label}", flush=True)


if __name__ == "__main__":
    main()
