"""Run nbNODE on the Tettamanti_Boshier dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from nbNODE import checkpoint, experiment, load_study_data, training

from . import config as project_config


script_dir = Path(__file__).resolve().parent
project_dir = script_dir.parent.parent
data_root = project_dir / "data_input"

id_column = "sampleID"
metadata_columns = ["sampleID", "community", "subject", "time"]


class TettamantiBoshierAdapter:
    config = project_config.experiment_config
    experiment_name = "nbNODE"
    checkpoint_root = project_dir / "results" / "checkpoints" / experiment_name
    log_root = project_dir / "logs" / experiment_name
    checkpoint_filename = "checkpoint.pt"
    checkpoint_format_version = checkpoint.CHECKPOINT_FORMAT_VERSION
    dataset_keys = ("Tettamanti_Boshier",)

    def _validate_dataset_key(self, dataset_key: str) -> None:
        if dataset_key not in self.dataset_keys:
            raise ValueError(f"Unknown Tettamanti_Boshier dataset: {dataset_key!r}")

    def validate_contract(self) -> None:
        if self.config.dynamics_loss_type != "dirichlet":
            raise ValueError("The real-data nbNODE experiment requires dirichlet loss")

    def outer_task_fields(self, dataset_key: str) -> Dict[str, Any]:
        self._validate_dataset_key(dataset_key)
        return {}

    def dataset_dir(self, dataset_key: str) -> Path:
        self._validate_dataset_key(dataset_key)
        return data_root

    def result_variant_dir(
        self, dataset_key: str, dynamics_loss_type: str
    ) -> Path:
        self._validate_dataset_key(dataset_key)
        if dynamics_loss_type != self.config.dynamics_loss_type:
            raise ValueError(f"Unexpected dynamics loss: {dynamics_loss_type!r}")
        return self.checkpoint_root

    def build_tasks(self) -> List[Dict[str, Any]]:
        dataset_key, = self.dataset_keys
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

    def load_study_data_for_key(
        self, dataset_key: str
    ) -> experiment.LoadedStudyData:
        dataset_dir = self.dataset_dir(dataset_key)
        count_path = dataset_dir / "counts.tsv"
        metadata_path = dataset_dir / "metadata.tsv"
        for path in (count_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required real-data file not found: {path}")

        counts_by_taxon = pd.read_csv(count_path, sep="\t", index_col=0)
        metadata = pd.read_csv(
            metadata_path, sep="\t", dtype={id_column: str, "subject": str}
        )
        if counts_by_taxon.index.name != "taxon":
            raise ValueError("counts.tsv must use 'taxon' as its first column")
        if list(metadata.columns) != metadata_columns:
            raise ValueError(f"metadata.tsv columns must be {metadata_columns}")
        count = counts_by_taxon.T.rename_axis("sample_id").reset_index()
        metadata = metadata.rename(columns={id_column: "sample_id"})

        data = load_study_data(
            count=count,
            metadata=metadata,
            count_pseudocount=self.config.count_pseudocount,
        )
        for name, path in (("count", count_path), ("metadata", metadata_path)):
            data.input_fingerprints[name]["path"] = str(path)
        return data

    def dataset_label(self, dataset_key: str) -> str:
        self._validate_dataset_key(dataset_key)
        return f"dataset={dataset_key}"

    def checkpoint_training_extras(self, task: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "source_metadata_columns": list(metadata_columns),
            "real_observation_times": "metadata.tsv:time",
        }

    def model_config_extras(self, data: Any, fitted: Any) -> Dict[str, Any]:
        del data, fitted
        return {}

    def data_log_messages(self, data: Any) -> List[str]:
        return []


adapter = TettamantiBoshierAdapter()


def main() -> None:
    experiment.validate_contract(adapter)
    training.validate_parallel_resources(adapter.config.cv_parallel_jobs)
    experiment.configure_worker(adapter.config)
    tasks = adapter.build_tasks()
    if not tasks:
        print("Tettamanti_Boshier: compatible checkpoint exists; skipped.", flush=True)
        return
    task, = tasks
    label = adapter.dataset_label(task["dataset_key"])
    print(f"Starting {label}", flush=True)
    experiment.run_one_task(adapter, task)
    print(f"Completed {label}", flush=True)


if __name__ == "__main__":
    main()
