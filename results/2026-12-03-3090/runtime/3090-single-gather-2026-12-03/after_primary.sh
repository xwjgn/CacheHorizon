set -eu
cd /root/rivermind-data/CacheHorizon/repo
out=../runtime/3090-single-gather-2026-12-03
py=/opt/cachehorizon/envs/hf/bin/python
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
while [ ! -f "$out/raw/legacy-2048.json" ]; do
    sleep 10
done
flock /tmp/cachehorizon-project-gpu.lock "$py" "$out/check_checkpoint.py" > "$out/short-check.log" 2>&1
flock /tmp/cachehorizon-project-gpu.lock "$py" "$out/probe_gather.py" > "$out/gather-probe.log" 2>&1
"$py" -u "$out/follow_on.py" > "$out/follow-on.log" 2>&1
