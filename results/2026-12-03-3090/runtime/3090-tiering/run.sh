#!/bin/bash
set -euo pipefail
r=/root/rivermind-data/CacheHorizon/runtime/3090-tiering
cd /root/rivermind-data/CacheHorizon/repo
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for spec in "$@"; do
  IFS=, read -r mode level length <<< "$spec"
  flock /tmp/cachehorizon-project-gpu.lock /opt/cachehorizon/envs/hf/bin/python "$r/verify_three_tiers.py" "$mode" "$level" "$length" > "$r/$mode-$level-$length.log" 2>&1 || { tail -15 "$r/$mode-$level-$length.log"; exit 1; }
  tail -1 "$r/$mode-$level-$length.log"
done
