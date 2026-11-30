#!/bin/bash
set -e -o pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u -m experiments.nbNODE_realdata.bootstrap
