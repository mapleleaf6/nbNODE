#!/bin/bash
set -e -o pipefail

usage="Usage: bash $0 [--skip-bootstrap]"
if (( $# > 1 )); then
    printf "%s\n" "$usage" >&2
    exit 2
fi

case "${1-}" in
    ""|--skip-bootstrap) ;;
    -h|--help)
        printf "%s\n" "$usage"
        exit 0
        ;;
    *)
        printf "%s\n" "$usage" >&2
        exit 2
        ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
bash "$script_dir/run.sh"
if [[ "${1-}" != --skip-bootstrap ]]; then
    bash "$script_dir/bootstrap.sh"
fi
