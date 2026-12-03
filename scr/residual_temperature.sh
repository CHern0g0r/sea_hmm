#!/usr/bin/env bash
set -euo pipefail

: "${SLURM_JOB_ID:?run this launcher through Slurm}"
: "${SLURM_JOB_NAME:?a Slurm job name is required}"
remote_root=/shared/home/fedor.chernogorskii/agent
code="$remote_root/code/sea_hmm"
art="$remote_root/art/sea_hmm/$SLURM_JOB_NAME"
cd "$code"

export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$code/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export UV_CACHE_DIR="$remote_root/art/sea_hmm/.uv-cache"
export UV_PYTHON_INSTALL_DIR="$art/cache/python"
python_version=$(cat .python-version)
python_request=$(uv python find "$python_version" 2>/dev/null || printf '%s\n' "$python_version")
lock_hash=$(sha256sum uv.lock | cut -d ' ' -f1)
export UV_PROJECT_ENVIRONMENT="$art/environments/$lock_hash"
mkdir -p "$art/environments"
(
    flock 9
    if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.residual-ready" ]]; then
        uv sync --locked --no-install-project --python "$python_request"
        touch "$UV_PROJECT_ENVIRONMENT/.residual-ready"
    fi
) 9>"$art/environments/$lock_hash.lock"

exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m sea_hmm.selection.residual_temperature \
    --config-root "$code/cfg" --output "$art/runs/$SLURM_JOB_ID" "$@"
