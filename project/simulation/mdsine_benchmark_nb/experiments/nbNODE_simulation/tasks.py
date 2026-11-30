"""Generate candidate tasks and check their expected files in parallel."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

data_root = Path("synthetic/data")
time_points_path = Path("synthetic/time_points.txt")
log_root = Path("logs/nbNODE")

# Dataset settings as (cohort size, observation count, dispersion).
dataset_settings = [
    (3, 27, 0.06),
    (10, 27, 0.06),
    (20, 27, 0.06),
]
bootstrap_settings = dataset_settings
trial_seeds = [1]

check_parallel_jobs = 10
overwrite = False


def result_directory(data_root, dataset_key):
    return Path(data_root) / dataset_key / "reads" / "nbNODE"


def generate_tasks(project_dir):
    project_dir = Path(project_dir).resolve()
    paths = {
        name: str((project_dir / path).resolve())
        for name, path in (
            ("data_root", data_root),
            ("time_points_path", time_points_path),
            ("log_root", log_root),
        )
    }
    resolved_data_root = Path(paths["data_root"])
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be True or False")
    if check_parallel_jobs < 1:
        raise ValueError("check_parallel_jobs must be positive")
    if len(set(bootstrap_settings)) != len(bootstrap_settings):
        raise ValueError("Bootstrap branches must be unique")
    if not set(bootstrap_settings).issubset(dataset_settings):
        raise ValueError("Bootstrap branches must be configured training branches")

    candidates = [
        {
            "dataset_key": (
                f"cohort_{cohort}/obsnum_{observations}/"
                f"dispersion_{dispersion}/trial_{seed}"
            ),
            "cohort_size": cohort,
            "observation_count": observations,
            "dispersion": dispersion,
            "trial_seed": seed,
        }
        for cohort, observations, dispersion in dataset_settings
        for seed in trial_seeds
    ]
    if len({record["dataset_key"] for record in candidates}) != len(candidates):
        raise ValueError("Dataset parameter combinations must be unique")

    def check_candidate(record):
        key = record["dataset_key"]
        reads_dir = resolved_data_root / key / "reads"
        for name in ("count.csv", "metadata.csv"):
            if not (reads_dir / name).is_file():
                raise FileNotFoundError(f"Generate the configured dataset first: {reads_dir / name}")
        return (result_directory(resolved_data_root, key) / "checkpoint.pt").is_file()

    with ThreadPoolExecutor(max_workers=check_parallel_jobs) as pool:
        checkpoint_exists = list(pool.map(check_candidate, candidates))
    return {
        "project_dir": str(project_dir),
        "paths": paths,
        "datasets": candidates,
        "training_dataset_keys": [
            record["dataset_key"] for record, exists in zip(candidates, checkpoint_exists)
            if overwrite or not exists
        ],
        "bootstrap_dataset_keys": [
            record["dataset_key"] for record in candidates
            if (record["cohort_size"], record["observation_count"], record["dispersion"])
            in bootstrap_settings
        ],
        "overwrite": overwrite,
    }


def main():
    print(json.dumps(generate_tasks(Path.cwd()), indent=2))


if __name__ == "__main__":
    main()
