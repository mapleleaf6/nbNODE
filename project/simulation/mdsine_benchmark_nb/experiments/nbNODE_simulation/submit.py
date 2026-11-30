"""Load saved simulation task manifests."""

import json
from pathlib import Path


def load_adapter(manifest_path, *, bootstrap_only=False):
    from nbNODE import BootstrapConfig, ExperimentConfig
    from .nbNODE import SimulationAdapter

    manifest = json.loads(Path(manifest_path).read_text())
    return SimulationAdapter(
        task_list=manifest,
        config=ExperimentConfig(**manifest["experiment_config"]),
        bootstrap_config=BootstrapConfig(**manifest["bootstrap_config"]),
        observation_times=manifest["observation_times"],
        bootstrap_only=bootstrap_only,
    )
