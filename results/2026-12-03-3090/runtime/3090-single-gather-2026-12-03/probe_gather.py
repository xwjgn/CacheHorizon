"""Measure gather-only allocated peaks at the 64K boundary, outside timed model runs."""
import json
from pathlib import Path
import statistics
import sys
import torch

study = Path(__file__).resolve().parent
sys.path.insert(0,str(study/"source/src"))
from proj21_hf.cache import TieredLayer
from proj21_hf.single_gather import gather_kv
from types import SimpleNamespace

@torch.inference_mode()
def run():
    torch.manual_seed(17)
    result = {}
    shape = (1, 8, 128)
    for n in (65536, 65567):
        # Distinct blocks; include a partial final block after decode.
        parts = [torch.randn(min(1024, n-i), 2, *shape, device="cuda",dtype=torch.bfloat16)
                 for i in range(0,n,1024)]
        layer = SimpleNamespace(shape=shape,dtype=parts[0].dtype)
        old = lambda: TieredLayer._to_hf(layer, parts, parts[0].device)
        new = lambda: gather_kv(parts)
        a, b = old(), new()
        if not all(x.is_contiguous() and torch.equal(x,y) for x,y in zip(a,b,strict=True)):
            raise ValueError("gather bytes differ")
        del a,b
        row = {}
        for tag, func in (("legacy",old), ("direct",new)):
            for _ in range(3):
                tmp = func()
                del tmp
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            elapsed = []
            for _ in range(15):
                start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                pair = func()
                stop.record()
                stop.synchronize()
                elapsed.append(start.elapsed_time(stop))
                del pair
            row[tag] = {"peak_extra_bytes":torch.cuda.max_memory_allocated()-base,"median_ms":statistics.median(elapsed),
                        "samples_ms":elapsed}
        result[str(n)] = row
    (study/"gather-probe.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:{tag:(v["peak_extra_bytes"],round(v["median_ms"],3)) for tag,v in row.items()}
           for k,row in result.items()})
if __name__=="__main__":
    run()
