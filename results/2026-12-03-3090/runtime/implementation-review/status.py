"""Show actual server study progress (including unsuccessful outcomes)."""
import json
from collections import Counter
from pathlib import Path
from datetime import datetime
runtime=Path(__file__).resolve().parents[1]
for name,pattern in [('4B fixed','3090-4b/points/*.json'),('native varying chunk','3090-4b/native-chunks/*.json'),
                     ('capacity confirm','3090-4b/capacity-confirmation/*.json'),('4B calibration','3090-planner/cal-*.json'),
                     ('4B holdout','3090-planner/eval-*.json'),('8K ablations/small','3090-ablation/*-*.json')]:
    items={}
    for p in runtime.glob(pattern):
        try:v=json.loads(p.read_text())
        except ValueError:continue
        if isinstance(v,dict) and 'outcome' in v:items[p.name]=v['outcome']
    print(f'{name:23} {len(items):3} {dict(Counter(items.values()))}')
for rel in ['3090-4b/native-bracket.json','3090-4b/extended-capacity.json','3090-planner/fit.json','3090-planner/held-out-errors.txt','3090-planner/innovation/outcome.json','3090-planner/oracle-32k/outcome.json','3090-mode-a/http-summary.json','3090-mode-a/invariant-summary.json','implementation-review/demo/CacheHorizon-3090.webm']:
    path=runtime/rel
    if path.is_file() and path.stat().st_size:print('written',rel)
print(datetime.now().astimezone().isoformat(timespec='seconds'))
