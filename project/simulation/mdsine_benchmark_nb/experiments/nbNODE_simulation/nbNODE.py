"""Fit simulation datasets serially using the shared nbNODE package."""

from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np

from nbNODE import experiment, training
from nbNODE.checkpoint import CHECKPOINT_FORMAT_VERSION
from nbNODE.data import load_nbnode_csv_study

from . import config as project_config
from .tasks import generate_tasks, result_directory


class SimulationAdapter:
    experiment_name = "nbNODE"
    checkpoint_filename = "checkpoint.pt"
    checkpoint_format_version = CHECKPOINT_FORMAT_VERSION

    def __init__(
        self, task_list=None, config=None, bootstrap_config=None, observation_times=None,
        *, bootstrap_only=False,
    ):
        if task_list is None:
            task_list = generate_tasks(Path.cwd())
        self.project_dir = Path(task_list["project_dir"])
        self.paths = task_list["paths"]
        self.data_root = Path(self.paths["data_root"])
        self.checkpoint_root = self.data_root
        self.log_root = Path(self.paths["log_root"])
        self.records = task_list["datasets"]
        self.training_dataset_keys = tuple(task_list["training_dataset_keys"])
        self.overwrite = task_list["overwrite"]
        self.config = project_config.experiment_config if config is None else config
        self.bootstrap_config = (
            project_config.bootstrap_config if bootstrap_config is None else bootstrap_config
        )
        self.observation_times = (
            np.loadtxt(self.paths["time_points_path"], ndmin=1).tolist()
            if observation_times is None else observation_times
        )
        self.dataset_keys = tuple(record["dataset_key"] for record in self.records)
        # Older manifests applied bootstrap to every configured dataset.
        self.bootstrap_dataset_keys = tuple(task_list.get("bootstrap_dataset_keys", self.dataset_keys))
        if (
            len(set(self.bootstrap_dataset_keys)) != len(self.bootstrap_dataset_keys)
            or not set(self.bootstrap_dataset_keys).issubset(self.dataset_keys)
        ):
            raise ValueError("Bootstrap task keys must be unique configured datasets")
        if bootstrap_only:
            selected = set(self.bootstrap_dataset_keys)
            self.records = [record for record in self.records if record["dataset_key"] in selected]
            self.dataset_keys = tuple(record["dataset_key"] for record in self.records)
            self.training_dataset_keys = ()
        self._records_by_key = {record["dataset_key"]: record for record in self.records}

    def validate_contract(self):
        if not self.dataset_keys or len(set(self.dataset_keys)) != len(self.dataset_keys):
            raise ValueError("Simulation dataset keys must be nonempty and unique")
        if (
            len(set(self.training_dataset_keys)) != len(self.training_dataset_keys)
            or not set(self.training_dataset_keys).issubset(self.dataset_keys)
        ):
            raise ValueError("Training task keys must be unique configured datasets")
        if not isinstance(self.overwrite, bool):
            raise ValueError("overwrite must be True or False")
        if self.config.dynamics_loss_type != "dirichlet":
            raise ValueError("This simulation workflow requires dirichlet loss")
        times = np.asarray(self.observation_times, dtype=float)
        if times.ndim != 1 or len(times) < 2 or not np.isfinite(times).all():
            raise ValueError("Invalid observation times")
        if times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("Observation times must increase strictly from zero")
        for record in self.records:
            if record["cohort_size"] < self.config.cv_folds:
                raise ValueError("Each dataset needs at least cv_folds subjects")
            if not 2 <= record["observation_count"] <= len(times):
                raise ValueError("Observation count exceeds the time schedule")

    def outer_task_fields(self, dataset_key):
        return {
            key: value for key, value in self._records_by_key[dataset_key].items()
            if key != "dataset_key"
        }

    def total_task_count(self):
        return len(self.training_dataset_keys)

    def result_variant_dir(self, dataset_key, dynamics_loss_type):
        if dynamics_loss_type != self.config.dynamics_loss_type:
            raise ValueError(f"Unexpected dynamics loss: {dynamics_loss_type}")
        self._records_by_key[dataset_key]
        return result_directory(self.data_root, dataset_key)

    def log_variant_dir(self, dataset_key, dynamics_loss_type):
        self.result_variant_dir(dataset_key, dynamics_loss_type)
        return self.log_root / dataset_key

    def build_tasks(self):
        tasks = []
        for index, dataset_key in enumerate(self.training_dataset_keys):
            result_dir = self.result_variant_dir(dataset_key, self.config.dynamics_loss_type)
            tasks.append({
                "dataset_key": dataset_key,
                **self.outer_task_fields(dataset_key),
                "dynamics_loss_type": self.config.dynamics_loss_type,
                "lambda_ridge": self.config.lambda_ridge,
                "bnn_layers": self.config.bnn_layers,
                "global_task_idx": index + 1,
                "grid_task_idx": index + 1,
                "result_dir": result_dir,
                "checkpoint_path": result_dir / self.checkpoint_filename,
            })
        return tasks

    def load_study_data_for_key(self, dataset_key):
        record = self._records_by_key[dataset_key]
        data = load_nbnode_csv_study(
            self.data_root / dataset_key / "reads",
            count_pseudocount=self.config.count_pseudocount,
        )
        if len(data.subject_names) != record["cohort_size"]:
            raise ValueError(f"Unexpected trajectory count for {dataset_key}")
        if len(set(data.subject_names)) != record["cohort_size"]:
            raise ValueError(f"Unexpected subject count for {dataset_key}")
        expected_times = np.asarray(self.observation_times[:record["observation_count"]])
        for times in data.times_list:
            if not np.array_equal(times, expected_times):
                raise ValueError(f"Observation times differ from the time schedule: {dataset_key}")
        return data

    def dataset_label(self, dataset_key):
        record = self._records_by_key[dataset_key]
        return (
            f"cohort={record['cohort_size']}, "
            f"observations={record['observation_count']}, "
            f"dispersion={record['dispersion']}, trial={record['trial_seed']}"
        )

    def checkpoint_training_extras(self, task):
        return {
            **self.outer_task_fields(task["dataset_key"]),
            "trajectory_key_columns": ["subject"],
            "cv_group_columns": ["subject"],
            "metadata_columns": ["sample_id", "community", "subject", "time"],
        }

    def model_config_extras(self, data, fitted):
        return {}

    def data_log_messages(self, data):
        return [f"observations={data.data_summary['n_observations']}"]


def run_tasks(adapter, tasks=None):
    if not adapter.dataset_keys:
        print("No datasets found", flush=True)
        return
    experiment.validate_contract(adapter)
    if tasks is None:
        tasks = adapter.build_tasks()
    print(
        f"Configured datasets: {len(adapter.dataset_keys)}; "
        f"tasks to run: {len(tasks)}; overwrite={adapter.overwrite}",
        flush=True,
    )
    if not tasks:
        return
    training.validate_parallel_resources(adapter.config.cv_parallel_jobs)
    experiment.configure_worker(adapter.config)
    for position, task in enumerate(tasks, 1):
        checkpoint_path = task["checkpoint_path"]
        # A result may have appeared since the task list was generated.
        if checkpoint_path.is_file() and not adapter.overwrite:
            print(f"[{position}/{len(tasks)}] Skip existing", flush=True)
            continue
        if adapter.overwrite:
            # Bootstrap samples and estimates belong to this specific fitted model.
            bootstrap_dir = task["result_dir"] / "bootstrap"
            if bootstrap_dir.exists():
                shutil.rmtree(bootstrap_dir)
            checkpoint_path.unlink(missing_ok=True)
        print(f"[{position}/{len(tasks)}] Start", flush=True)
        experiment.run_one_task(adapter, task)
        print(f"[{position}/{len(tasks)}] Finished", flush=True)


def main():
    run_tasks(SimulationAdapter())


if __name__ == "__main__":
    main()
