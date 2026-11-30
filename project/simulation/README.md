# Simulation Benchmark

## Tutorial

Run the [notebook](simulation_tutorial.ipynb) with the `nbnode-env` kernel.

## Directory Layout

```text
mdsine_benchmark_nb/
├── create_datasets.py                  # Synthetic data generator
├── experiments/nbNODE_simulation/      # Model training, CV, and parametric bootstrap
└── synthetic/
    ├── glv.npz                         # Ground-truth gLV parameters and initial-state priors
    ├── time_points.txt                 # Observation times
    └── data/                           # Pre-generated trials and fitted nbNODE outputs
```

## Workflow

### 1. Generate synthetic data (optional)

The three synthetic datasets are included in [`mdsine_benchmark_nb/synthetic/data/`](mdsine_benchmark_nb/synthetic/data/).

To generate the data, run the following commands from the repository root.

```bash
conda activate nbnode-env
git clone https://github.com/gerberlab/MDSINE2
pip install MDSINE2/.

cd project/simulation/mdsine_benchmark_nb
python create_datasets.py
```

### 2. Fit nbNODE and run parametric bootstrap

Use [`tasks.py`](mdsine_benchmark_nb/experiments/nbNODE_simulation/tasks.py) to select the simulation settings and trials to run. Use [`config.py`](mdsine_benchmark_nb/experiments/nbNODE_simulation/config.py) to configure model fitting, cross-validation, and parametric bootstrap.

From the repository root, enter the simulation directory and choose a command to fit the models.

```bash
cd project/simulation/mdsine_benchmark_nb

# Fit models and run bootstrap
bash experiments/nbNODE_simulation/submit.sh

# Training only (equivalent: bash experiments/nbNODE_simulation/submit.sh --skip-bootstrap)
bash experiments/nbNODE_simulation/run.sh
```

To run bootstrap using existing model checkpoints, run this command from the simulation directory.

```bash
bash experiments/nbNODE_simulation/bootstrap.sh
```
