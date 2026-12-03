"""One measured nearest-neighbour ablation and the next requested capacity boundary."""
from run_study import run, cases, study
import json

cases["direct-1024-r1"] = {"chunk":1024,"single_gather":True,"resident":"spread:1"}
# The existing 16K/32K block-size study found fewer copy submissions at 4096.
# Keep that knob separate from the primary 1024-block single-gather comparison.
for name, chunk, direct in (("direct-2048-b4096",2048,True), ("legacy-1024-b4096",1024,False),
                            ("legacy-2048-b4096",2048,False)):
    cases[name] = {"chunk":chunk,"single_gather":direct,"block_tokens":4096}
follow = ["direct-2048-b4096","legacy-1024-b4096","legacy-2048-b4096",
          "direct-1024-r1","direct-2048-r1","direct-128k-512"]
(study/"follow-on-protocol.json").write_text(json.dumps({k:cases[k] for k in follow},indent=2)+"\n")
for name in follow:
    run(name)
