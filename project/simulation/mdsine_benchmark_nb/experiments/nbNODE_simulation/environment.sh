#!/bin/bash
# Source this file from the simulation launchers.
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

source ~/.bashrc
conda activate nbnode-env

export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
