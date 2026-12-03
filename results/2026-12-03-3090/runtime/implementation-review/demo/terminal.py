"""Record real checks. The caller serializes GPU use before starting this process."""
from pathlib import Path
import json
import os
import statistics
import subprocess
import sys

demo = Path(__file__).resolve().parent
runtime = demo.parents[1]
repo = runtime.parent / 'repo'
hf = '/opt/cachehorizon/envs/hf/bin/python'

def read(path):
    return json.loads(path.read_text())

def show(title):
    print('\n' + title, flush=True)

show("1. Live device query")
subprocess.run(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],check=True)
show("2. Live GPU test across a 256-token attention window")
arch = read(runtime/'3090-window/verification.json')['protocol']
print('GPT-Neo-125M | 309 input tokens | chunks of 73 | 8 generated tokens', flush=True)
with (demo/'gpu.log').open('w') as log:
    subprocess.run([hf,repo/'scripts/check_window_cache.py','--checkpoint',arch['checkpoint'],
                    '--prompt-file',arch['prompt_file'],'--out',demo/'live-window'],cwd=repo,
                   env={**os.environ,'PYTHONPATH':str(repo/'src'),'HF_HUB_OFFLINE':'1'},
                   check=True,stdout=log,stderr=subprocess.STDOUT)
window = read(demo/'live-window/verification.json')
assert window['passed']
for name, details in window['methods'].items():
    assert details['pass_same_path']
    print(f"{name:7}  same-path logits and final KV match",flush=True)
outside = [mask['outside_nonzero'] for mask in window['masks'] if mask['type']=='local']
assert outside == [0]*6
print('All six local layers assign zero attention outside the window.',flush=True)
show("3. Recheck archived vLLM cache-pressure requests")
a = runtime/'3090-mode-a'
subprocess.run([hf,repo/'scripts/check_mode_a_smoke.py','--native',a/'native-2','--cpu',a/'cpu-3',
                '--tiered',a/'tiered-3','--cold',a/'tiered-cold','--output',demo/'checked-mode-a.json'],
               check=True,stdout=subprocess.DEVNULL)
result = read(demo/'checked-mode-a.json')
print(f"{result['requests_per_engine']} requests per engine; all four configurations returned identical token IDs.")
print(f"Final cached tokens (native / CPU / tiered / cold): {result['final_cached_tokens']}")
read_job = result['evidence']['tiered-cold']['jobs_read'][0]
print(f"File payload {read_job['bytes']:,} bytes; worker kernel reads {read_job['kernel_read_bytes']:,} bytes.")
show("4. Review archived Qwen3-4B results")
short = read(runtime/'3090-4b/short/verification.json')
print(f"Same 512-token chunks: {short['passes_same_path']}; B3 final KV audited: {short['methods']['B3']['kv_bytes_checked']:,} B.")
print(f"Whole-vs-chunk BF16 passed original tolerance: {short['passes_whole_vs_chunk']}.")
for name in ('native','offloaded','B2','B3'):
    row = read(runtime/f'3090-4b/points/32k-{name}.json')
    assert len(row['runs']) == 3
    latency = statistics.median(r['e2e_seconds'] for r in row['runs'])
    print(f"32K  {name:10}  median E2E {latency:7.3f} s  (3 runs, 32 output tokens)")
print('Evidence paths and reproduction commands are in the accompanying report.',flush=True)
