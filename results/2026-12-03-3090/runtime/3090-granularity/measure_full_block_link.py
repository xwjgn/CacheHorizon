from pathlib import Path
from statistics import median
import json,datetime
from proj21_hf.bench import link_bandwidth,environment
output=Path('/root/rivermind-data/CacheHorizon/runtime/3090-granularity/full-block-bandwidth.json')
sets=[link_bandwidth(sizes=(4<<20,16<<20),repeats=20) for _ in range(5)]
rates={}
for i in range(2):
 rates[sets[0][i]['bytes']]={k:median(s[i][k] for s in sets) for k in ('h2d_bytes_per_s','d2h_bytes_per_s','duplex_bytes_per_s')}
output.write_text(json.dumps(dict(device=environment(),timestamp=datetime.datetime.now().astimezone().isoformat(),rates_bytes_per_s=rates,raw=sets,method='project link_bandwidth pinned memory; five runs, warmup and 20 timed copies per size/direction; duplex counts both directions'),indent=2)+'\n')
print(rates)
