#!/bin/bash
set -e -o pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dataset_keys=(DSM27147 MS008 MS001 MS014)
for dataset_key in "${dataset_keys[@]}"; do
    printf "Running nbNODE: %s\n" "$dataset_key"
    bash "$script_dir/nbNODE.sh" "$dataset_key"
done
