"""Expand a verified compact2 relay into readable JSONL (one row per point).

usage: python expand2.py COMPACT.txt OUT.jsonl [SAMPLES.json]
SAMPLES.json: optional list (in row order) of {"n":..,"dedicated_mib_max":..,"shared_mib_max":..}
from the device-side WMI sampler; added to each row as "gpu_process_memory".
"""
import json, sys

lines = [l for l in open(sys.argv[1], encoding="utf-8").read().splitlines() if l.startswith("{")]
rows = [json.loads(l.rpartition("\t")[0]) for l in lines]
head, body = rows[0], rows[1:]
schema, lf = head["schema"], head["layer_forwards"]
samples = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else None
out = []
for i, row in enumerate(body):
    row = dict(row)
    for run in row.get("runs", []):
        for key, value in list(run.items()):
            if key == "layer_forwards":
                run[key] = [dict(zip(lf, f)) for f in value]
            elif key == "layout" and isinstance(value, dict):
                if isinstance(value.get("forwards"), list):
                    value["forwards_rle"] = value.pop("forwards")
                for sub, item in list(value.items()):
                    keys = schema.get("layout." + sub)
                    if keys and isinstance(item, list) and len(item) == len(keys):
                        value[sub] = dict(zip(keys, item))
            elif key in schema and isinstance(value, list) and len(value) == len(schema[key]):
                run[key] = dict(zip(schema[key], value))
    for key in ("env", "manifest"):
        row.setdefault(key, head[key])
    if samples is not None:
        row["gpu_process_memory"] = samples[i]
    out.append(row)
with open(sys.argv[2], "w", encoding="utf-8", newline="\n") as f:
    for row in out:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(len(out), "rows")
