#!/usr/bin/env bash
set -euo pipefail

: "${SLURM_JOB_ID:?run this launcher through Slurm}"
: "${SLURM_JOB_NAME:?a Slurm job name is required}"
remote_root=/shared/home/fedor.chernogorskii/agent
code="$remote_root/code/sea_hmm"
art="$remote_root/art/sea_hmm/$SLURM_JOB_NAME"

mode=${1:-}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in
    worker)
        if [[ $# != 4 || ! $1 =~ ^[[:alnum:]][[:alnum:]_.-]*$ ]]; then
            echo "Usage: $0 worker SUITE PROCESS MODEL TRAIN_SIZE" >&2
            exit 2
        fi
        suite=$1
        shift
        args=(run --root "$art/suites/$suite" "$@")
        ;;
    smoke)
        if [[ $# != 0 ]]; then
            echo "Usage: $0 smoke" >&2
            exit 2
        fi
        args=(smoke --root "$art/validation/smoke/$SLURM_JOB_ID")
        ;;
    pilot)
        if [[ $# != 1 || ( $1 != lstm && $1 != transformer ) ]]; then
            echo "Usage: $0 pilot {lstm|transformer}" >&2
            exit 2
        fi
        ;;
    *)
        echo "Usage: $0 {worker|smoke|pilot} [arguments]" >&2
        exit 2
        ;;
esac

cd "$code"
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$code/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export UV_CACHE_DIR="$remote_root/art/sea_hmm/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$art/cache/python"
python_version=$(cat .python-version)
lock_hash=$(sha256sum uv.lock | cut -d ' ' -f1)
export UV_PROJECT_ENVIRONMENT="$art/environments/$lock_hash"
mkdir -p "$art/environments"
(
    flock 9
    if [[ ! -x "$UV_PROJECT_ENVIRONMENT/bin/python" || ! -f "$UV_PROJECT_ENVIRONMENT/.exp2-ready" ]]; then
        uv sync --locked --no-install-project --python "$python_version"
        touch "$UV_PROJECT_ENVIRONMENT/.exp2-ready"
    fi
) 9>"$art/environments/$lock_hash.lock"

runner=("$UV_PROJECT_ENVIRONMENT/bin/python" -u -m sea_hmm.experiments.exp2 --config-root "$code/cfg")
if [[ $mode == pilot ]]; then
    pilot_cells=$("${runner[@]}" --profile pilot list)
    IFS=$'\t' read -r process model train_size _ < <(awk -v model="$1" '$2 == model' <<< "$pilot_cells")
    args=(--profile pilot run --root "$art/validation/pilot" "$process" "$model" "$train_size")
fi
exec "${runner[@]}" "${args[@]}" --attempt "$SLURM_JOB_ID" --device cuda
