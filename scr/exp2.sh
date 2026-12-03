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
    process)
        if [[ $# != 1 || ! $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
            echo "Usage: $0 process SUITE" >&2
            exit 2
        fi
        : "${SLURM_ARRAY_TASK_ID:?a Slurm array task ID is required}"
        : "${SLURM_ARRAY_TASK_COUNT:?a Slurm array task count is required}"
        suite=$1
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
        echo "Usage: $0 {process|smoke|pilot} [arguments]" >&2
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
if [[ $mode == process ]]; then
    process_names=$("${runner[@]}" list | cut -f1 | uniq)
    mapfile -t processes <<< "$process_names"
    if [[ -z $process_names || ${#processes[@]} -ne $SLURM_ARRAY_TASK_COUNT ||
          $SLURM_ARRAY_TASK_ID -ge ${#processes[@]} ]]; then
        echo "SLURM array indices must match the Experiment 2 process list." >&2
        exit 2
    fi
    process=${processes[$SLURM_ARRAY_TASK_ID]}
    args=(run-process --root "$art/suites/$suite" --attempt "$SLURM_JOB_ID" --device cuda "$process")
    export OMP_NUM_THREADS=$((OMP_NUM_THREADS / 2))
    export MKL_NUM_THREADS="$OMP_NUM_THREADS"
    echo "Running $process with one worker per architecture ($OMP_NUM_THREADS CPU threads each)."
    "${runner[@]}" "${args[@]}" lstm &
    lstm_pid=$!
    "${runner[@]}" "${args[@]}" transformer &
    transformer_pid=$!
    status=0
    wait "$lstm_pid" || status=$?
    wait "$transformer_pid" || status=$?
    exit "$status"
fi
if [[ $mode == pilot ]]; then
    pilot_cells=$("${runner[@]}" --profile pilot list)
    IFS=$'\t' read -r process model train_size _ < <(awk -v model="$1" '$2 == model' <<< "$pilot_cells")
    args=(--profile pilot run --root "$art/validation/pilot" "$process" "$model" "$train_size")
fi
exec "${runner[@]}" "${args[@]}" --attempt "$SLURM_JOB_ID" --device cuda
