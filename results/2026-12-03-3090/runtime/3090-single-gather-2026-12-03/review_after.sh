set -eu
cd /root/rivermind-data/CacheHorizon/repo
out=../runtime/3090-single-gather-2026-12-03
py=/opt/cachehorizon/envs/hf/bin/python
export PYTHONPATH="$PWD/src:$PWD" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
while [ ! -f "$out/tests.done" ]; do sleep 8; done
flock /tmp/cachehorizon-project-gpu.lock timeout 600 "$py" "$out/diagnose_oom.py" > "$out/oom-diagnostic.log" 2>&1
flock /tmp/cachehorizon-project-gpu.lock "$py" -m unittest -v tests.integration.hf.test_single_gather tests.gpu.test_single_gather_cuda tests.unit.test_single_gather_planner > "$out/targeted-final.log" 2>&1
flock /tmp/cachehorizon-project-gpu.lock "$py" -m unittest discover -s tests -t . -v > "$out/full-final.log" 2>&1
date -u > "$out/review.done"
