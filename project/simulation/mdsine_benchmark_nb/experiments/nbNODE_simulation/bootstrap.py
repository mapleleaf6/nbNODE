"""Run bootstrap for the configured simulation branches."""

from contextlib import redirect_stdout
import os
from pathlib import Path

from nbNODE import bootstrap as bootstrap_api

from .nbNODE import SimulationAdapter
from .submit import load_adapter


def main():
    manifest_path = os.environ.get("NBNODE_TASK_MANIFEST")
    adapter = (
        load_adapter(manifest_path, bootstrap_only=True)
        if manifest_path else SimulationAdapter(bootstrap_only=True)
    )
    log_dir = (
        Path(manifest_path).resolve().parent / "bootstrap"
        if manifest_path else adapter.log_root / "bootstrap"
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    with (log_dir / "process.txt").open("a", buffering=1) as output:
        with redirect_stdout(output):
            bootstrap_api.run_pipeline(adapter)


if __name__ == "__main__":
    main()
