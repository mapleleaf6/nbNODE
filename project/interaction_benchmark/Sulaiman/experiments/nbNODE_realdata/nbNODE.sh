#!/bin/bash
set -e -o pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

export NBNODE_DATASET="${1:?Provide one dataset: DSM27147, MS001, MS008, or MS014}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u -m experiments.nbNODE_realdata.nbNODE
