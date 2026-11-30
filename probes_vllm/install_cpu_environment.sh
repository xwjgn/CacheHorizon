#!/bin/sh
# Reproduce the verified CPU-only interface-probe environment, not GPU serving.
set -eu
proj21_script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
proj21_cpu_env=${1:-"$proj21_script_dir/env_vllm_cpu_reproduced"}
if [ -e "$proj21_cpu_env" ]; then
    echo "Choose a new environment path; this script does not replace an existing environment." >&2
    exit 2
fi
uv venv --python 3.12 "$proj21_cpu_env"
uv pip install --python "$proj21_cpu_env/bin/python" \
    --index https://download.pytorch.org/whl/cpu \
    --default-index https://pypi.org/simple \
    --index-strategy unsafe-best-match \
    --only-binary :all: \
    -r "$proj21_script_dir/requirements_vllm_cpu_direct.txt"
uv pip check --python "$proj21_cpu_env/bin/python"
