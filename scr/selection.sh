#!/usr/bin/env bash
set -euo pipefail

mode=${1:?specify smoke, oracle, gpu, or predictor}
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
python_version=$(cat .python-version)
python_request=$(uv python find "$python_version" 2>/dev/null || printf '%s\n' "$python_version")
export UV_PYTHON_INSTALL_DIR="$art/cache/python"
lock_hash=$(sha256sum uv.lock | cut -d ' ' -f1)
export UV_PROJECT_ENVIRONMENT="$art/environments/$lock_hash"
mkdir -p "$art/environments"
(
    flock 9
    if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.selection-ready" ]]; then
        uv sync --locked --no-install-project --python "$python_request"
        touch "$UV_PROJECT_ENVIRONMENT/.selection-ready"
    fi
) 9>"$art/environments/$lock_hash.lock"

python="$UV_PROJECT_ENVIRONMENT/bin/python"
suite_id="${SEA_HMM_SUITE_ID:-production-v1}"
case "$mode" in
    smoke)
        suite_id="smoke-$SLURM_JOB_ID"
        suite="$art/suites/$suite_id"
        "$python" -m sea_hmm.selection --root "$suite" prepare --profile smoke
        for phase in oracle search repeat scale sizing refit benchmark test; do
            "$python" -m sea_hmm.selection --root "$suite" work --device cuda
            "$python" -m sea_hmm.selection --root "$suite" collect
        done
        "$python" - "$suite" <<'PY'
import json
from pathlib import Path
import sys

suite = Path(sys.argv[1])
report = json.loads((suite / "report.json").read_text())
assert report["status"] == "complete", report["status"]
assert all((suite / f"stage{stage}.json").is_file() for stage in (1, 2, 3))
assert any(group["benchmark_device"] != "cpu" for group in report["stage3"]["groups"].values())
PY
        ;;
    oracle)
        suite="$art/suites/$suite_id"
        "$python" -m sea_hmm.selection --root "$suite" prepare --profile production
        "$python" -m sea_hmm.selection --root "$suite" work --kind oracle --device cpu
        "$python" -m sea_hmm.selection --root "$suite" collect
        ;;
    gpu)
        suite="$art/suites/$suite_id"
        "$python" -m sea_hmm.selection --root "$suite" work --kind gpu --device cuda
        ;;
    predictor)
        suite_id=${2:?specify suite ID}
        profile=${3:?specify profile}
        role=${4:?specify predictor role}
        code_rev=${5:?specify code revision}
        scripts_rev=${6:?specify scripts revision}
        jobs=${7:-}
        if [[ ! $suite_id =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
            printf 'Invalid predictor suite ID\n' >&2
            exit 2
        fi
        suite="$art/suites/$suite_id"
        case "$role" in
            search-*|repeat-*|benchmark) device=cuda ;;
            *) device=cpu ;;
        esac
        status=0
        "$python" -m sea_hmm.selection --root "$suite" predictor-stage "$role" --profile "$profile" \
            --device "$device" --code-rev "$code_rev" --scripts-rev "$scripts_rev" --jobs "$jobs" || status=$?
        if [[ $status == 75 ]]; then
            scontrol requeue "$SLURM_JOB_ID"
        else
            exit "$status"
        fi
        ;;
    *)
        printf 'Unknown worker mode: %s\n' "$mode" >&2
        exit 2
        ;;
esac
