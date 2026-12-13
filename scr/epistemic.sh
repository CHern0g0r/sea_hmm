#!/usr/bin/env bash
set -euo pipefail

: "${SLURM_JOB_ID:?run this launcher through SLURM}"
: "${SLURM_JOB_NAME:?a SLURM job name is required}"
experiment=${1:?experiment module required}
shift
case "$experiment" in
    exp5|exp6|exp7|exp8) ;;
    *) echo "Unknown experiment $experiment" >&2; exit 2 ;;
esac

remote_root=/shared/home/fedor.chernogorskii/agent
code="$remote_root/code/sea_hmm"
art="$remote_root/art/sea_hmm/$SLURM_JOB_NAME"
cd "$code"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$code/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export UV_CACHE_DIR="$remote_root/art/sea_hmm/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$remote_root/art/sea_hmm/python"
lock_hash=$(sha256sum uv.lock | cut -d ' ' -f1)
export UV_PROJECT_ENVIRONMENT="$remote_root/art/sea_hmm/environments/$lock_hash"
mkdir -p "$(dirname -- "$UV_PROJECT_ENVIRONMENT")"
(
    flock 9
    if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" || ! -f "$UV_PROJECT_ENVIRONMENT/.epistemic-ready" ]]; then
        uv sync --locked --no-install-project --python "$(cat .python-version)"
        touch "$UV_PROJECT_ENVIRONMENT/.epistemic-ready"
    fi
) 9>"$UV_PROJECT_ENVIRONMENT.lock"

runner=("$UV_PROJECT_ENVIRONMENT/bin/python" -u -m "sea_hmm.experiments.$experiment" --config-root "$code/cfg")
command=${1:?experiment command required}
shift
if [[ $experiment == exp8 && $command != smoke ]]; then
    runner+=(--exp7-root "$remote_root/art/sea_hmm/sea-hmm-exp7/suites/exp7-m20-v1")
fi
if [[ $command == smoke ]]; then
    if [[ $experiment == exp8 ]]; then
        exec "${runner[@]}" smoke --root "$art/validation/smoke/$SLURM_JOB_ID" --device cuda "$@"
    fi
    exec "${runner[@]}" smoke --root "$art/validation/smoke/$SLURM_JOB_ID" --device cuda
fi

suite=${1:-}
if [[ ! $suite =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,59}$ ]]; then
    echo "Invalid suite name" >&2
    exit 2
fi
shift
if [[ $experiment == exp6 ]]; then
    source_suite=${1:-}
    if [[ ! $source_suite =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,59}$ ]]; then
        echo "Invalid Experiment 5 suite name" >&2
        exit 2
    fi
    shift
    runner+=(--exp5-root "$remote_root/art/sea_hmm/sea-hmm-exp5/suites/$source_suite")
fi
exec "${runner[@]}" "$command" --root "$art/suites/$suite" "$@"
