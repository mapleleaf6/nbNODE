#!/bin/bash
set -e -o pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/environment.sh"
python -B -u -m experiments.nbNODE_simulation.bootstrap
