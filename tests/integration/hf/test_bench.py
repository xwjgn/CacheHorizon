"""``proj21_hf.bench`` and ``scripts/b3_bench.py`` on the CPU with a tiny model.

Timing on the CPU means nothing; these tests check the plumbing the GPU
measurements rely on: every method generates the same tokens, the tiered
methods move exactly the predicted bytes, the layer spans and the prefill /
decode split are recorded, and the sweep and capacity commands run each point
in its own process. Any Transformers version with ``prefill_chunk_size``.
"""

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HAS_HF = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
ROOT = Path(__file__).resolve().parents[3]

if HAS_HF:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch

    from proj21_hf.bench import Point, resident_layers, run_point, search_capacity

PROMPT, NEW, CHUNK, BLOCK = 40, 5, 16, 4


def tiny(method, **changes):
    values = dict(method=method, model="tiny", prompt=PROMPT, new=NEW, chunk=CHUNK, block_tokens=BLOCK,
                  dtype="float32", attn="eager", device="cpu")
    values.update(changes)
    return Point(**values)


@unittest.skipUnless(HAS_HF, "needs torch and Transformers")
class Bench(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def run_ok(self, point):
        row = run_point(point)
        self.assertEqual(row["outcome"], "ok", row.get("traceback"))
        return row

    def test_pinned_local_checkpoint_and_tokenizer(self):
        import hashlib
        import struct

        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        from proj21_hf.bench import build_model, prepare_inputs

        revision = "a" * 40
        with tempfile.TemporaryDirectory() as folder:
            snapshot = Path(folder) / revision
            original = build_model(tiny("native"))
            with torch.no_grad():
                next(original.parameters()).fill_(0.125)
            original.save_pretrained(snapshot)
            raw = Tokenizer(WordLevel({"[UNK]": 0, "left": 5, "right": 7}, unk_token="[UNK]"))
            raw.pre_tokenizer = Whitespace()
            PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]").save_pretrained(snapshot)
            corpus = Path(folder) / "prompt.txt"
            corpus.write_text("left right " * 24, encoding="utf-8")
            kwargs = dict(checkpoint=str(snapshot), revision=revision, prompt_file=str(corpus), warmup=False)
            point = tiny("native", **kwargs)
            model = build_model(point)
            self.assertTrue(torch.equal(next(model.parameters()), next(original.parameters())))
            ids, source = prepare_inputs(point, model)
            self.assertEqual(ids.tolist(), [[5, 7] * (PROMPT // 2)])
            digest = hashlib.sha256(struct.pack("<" + "q" * PROMPT, *ids[0].tolist())).hexdigest()
            self.assertEqual(source["input_ids_sha256"], digest)
            self.assertEqual((source["weights"], source["model_revision"], source["tokenizer_revision"]),
                             ("checkpoint", revision, revision))
            self.assertEqual(self.run_ok(point)["provenance"], source)
            generated = self.run_ok(tiny("B3", **kwargs))
            self.assertEqual(generated["provenance"], source)
            self.assertEqual(len(generated["runs"][0]["token_seconds"]), NEW)
            cli_output = Path(folder) / "row.json"
            subprocess.run([sys.executable, str(ROOT / "scripts/b3_bench.py"), "point", "--method", "native",
                            "--model", "tiny", "--device", "cpu", "--attn", "eager", "--dtype", "float32",
                            "--prompt", str(PROMPT), "--new", str(NEW), "--chunk", str(CHUNK), "--checkpoint",
                            str(snapshot), "--revision", revision, "--prompt-file", str(corpus),
                            "--output", str(cli_output)], cwd=ROOT, check=True, capture_output=True)
            cli_row = json.loads(cli_output.read_text())
            self.assertEqual(cli_row["outcome"], "ok", cli_row.get("error"))
            self.assertEqual(cli_row["provenance"], source)
            with self.assertRaisesRegex(ValueError, "revision"):
                tiny("native", checkpoint=str(snapshot), revision="b" * 40)
            corpus.write_text("left", encoding="utf-8")
            self.assertEqual(run_point(point)["outcome"], "error")
            default_ids, default_source = prepare_inputs(tiny("native", checkpoint=str(snapshot), revision=revision),
                                                        model)
            self.assertEqual(tuple(default_ids.shape), (1, PROMPT))
            self.assertEqual(default_source["input_source"], "numbered_records_v1")

            from safetensors.torch import load_file, save_file
            weights = snapshot / "model.safetensors"
            tensors = load_file(str(weights))
            del tensors["model.layers.0.self_attn.q_proj.weight"]
            save_file(tensors, str(weights), metadata={"format": "pt"})
            with self.assertRaisesRegex(ValueError, "incomplete or incompatible checkpoint"):
                build_model(point)

    def test_gpt_neo_mixed_local_layers_use_the_real_checkpoint_entry(self):
        from dataclasses import replace
        from unittest.mock import patch
        from transformers import GPTNeoConfig, GPTNeoForCausalLM
        from proj21_hf import bench

        with self.assertRaisesRegex(ValueError, "real checkpoint"):
            Point(method="native", model="gpt-neo-125m", prompt=12, new=3, attn="eager")
        criteria = dict(vocab_size=32, hidden_size=16, num_layers=2, num_heads=2,
                        window_size=4, attention_layers=["global", "local"])
        config = GPTNeoConfig(vocab_size=32, hidden_size=16, num_layers=2, num_heads=2,
                              window_size=4, max_position_embeddings=32, attention_types=[[["global", "local"], 1]],
                              bos_token_id=1, eos_token_id=None, pad_token_id=0)
        with tempfile.TemporaryDirectory() as folder, patch.dict(bench.PRESETS, {"gpt-neo-125m": criteria}):
            path = Path(folder) / ("b" * 40)
            GPTNeoForCausalLM(config).save_pretrained(path)
            point = Point(method="native", model="gpt-neo-125m", checkpoint=str(path), revision=path.name,
                          prompt=12, new=3, chunk=5, block_tokens=4, attn="eager", device="cpu", dtype="float32",
                          layer_events=True)
            with self.assertRaisesRegex(ValueError, "eager attention"):
                replace(point, attn="sdpa")
            model = bench.build_model(point)
            ids = torch.arange(2, 14).view(1, -1)
            native = bench.measure_once(model, point, ids)
            layered = bench.measure_once(model, replace(point, method="B2"), ids)
            self.assertEqual(native["tokens_sha256"], layered["tokens_sha256"])
            self.assertTrue(layered["layer_calls"])

    def test_every_method_generates_the_same_tokens(self):
        rows = {m: self.run_ok(tiny(m)) for m in ("native", "B0", "B1", "B2")}
        rows["B3"] = self.run_ok(tiny("B3", resident="spread:1"))
        hashes = {m: row["runs"][0]["tokens_sha256"] for m, row in rows.items()}
        self.assertEqual(len(set(hashes.values())), 1, hashes)
        for row in rows.values():
            run = row["runs"][0]
            self.assertEqual(len(run["token_seconds"]), NEW)
            self.assertGreater(run["e2e_seconds"], 0)
            self.assertLessEqual(run["ttft_seconds"], run["e2e_seconds"])

    def test_tiered_bytes_match_the_prediction(self):
        for method, resident in (("B1", ""), ("B2", ""), ("B3", "spread:1"), ("B3", "first:2")):
            with self.subTest(method=method, resident=resident):
                run = self.run_ok(tiny(method, resident=resident))["runs"][0]
                flow, total = run["layout"]["traffic"], run["stats_total"]
                self.assertEqual(total["load_bytes"], flow["h2d_prefill"] + flow["h2d_decode"])
                self.assertEqual(total["writeback_bytes"], flow["d2h_prefill"] + flow["d2h_decode"])
                prefill, decode = run["stats_prefill"], run["stats_decode"]
                self.assertEqual(prefill["load_bytes"], flow["h2d_prefill"])
                self.assertEqual(decode["load_bytes"], flow["h2d_decode"])
                self.assertEqual(prefill["demands"] + decode["demands"], total["demands"])
        b0 = self.run_ok(tiny("B0"))["runs"][0]  # whole-layer write-back moves more than the new tokens
        self.assertGreater(b0["stats_total"]["writeback_bytes"], b0["layout"]["traffic"]["d2h_prefill"])

    def test_layer_events_and_repeats(self):
        row = self.run_ok(tiny("B2", layer_events=True, repeats=2))
        self.assertEqual(len(row["runs"]), 2)
        run = row["runs"][0]
        lengths, prefill = run["layout"]["forwards"], run["layout"]["prefill_forwards"]
        # Transformers 5: chunks of the prompt; 4.5x: chunks of all but its last token, then that token
        self.assertEqual(sum(lengths), PROMPT + NEW - 1)
        self.assertEqual(lengths[prefill:], [1] * (NEW - 1))
        self.assertEqual(lengths[0], CHUNK)
        starts = [sum(lengths[:i]) for i in range(len(lengths))]
        calls = run["layer_calls"]
        self.assertEqual(len(calls), 3 * len(lengths))
        self.assertEqual(sorted((c["chunk"], c["history"]) for c in calls),
                         sorted((n, h) for n, h in zip(lengths, starts) for _ in range(3)))
        self.assertTrue(all(c["seconds"] >= 0 for c in calls))
        forwards = run["layer_forwards"]  # what the device sends back instead of every call
        self.assertEqual([(f["chunk"], f["history"], f["layers"]) for f in forwards],
                         [(n, h, 3) for n, h in zip(lengths, starts)])
        self.assertAlmostEqual(sum(f["seconds"] for f in forwards), sum(c["seconds"] for c in calls))
        self.assertTrue(all(f["min_seconds"] <= f["first_seconds"] <= f["max_seconds"] for f in forwards))

    def test_copy_costs_are_counted(self):
        """Copies, bytes and host time per decode step (the per-block copy
        cost the GPU runs report); on the CPU there are no events or stalls."""
        for method, resident in (("B0", ""), ("B1", ""), ("B2", ""), ("B3", "spread:1")):
            with self.subTest(method=method):
                run = self.run_ok(tiny(method, resident=resident, profile=True))["runs"][0]
                stats, counters = run["stats_total"], run["counters_total"]
                self.assertEqual(counters["copies_h2d"], stats["loads"] + stats["wasted_prefetches"])
                self.assertEqual(counters["bytes_h2d"], stats["load_bytes"] + stats["wasted_prefetch_bytes"])
                self.assertEqual(counters["copies_d2h"], stats["writebacks"])
                self.assertEqual(counters["bytes_d2h"], stats["writeback_bytes"])
                self.assertEqual(counters["events"], 0)
                step = run["decode_step"]
                self.assertEqual(step["steps"], NEW - 1)
                self.assertGreater(step["copies_h2d"], 0)
                self.assertGreater(step["mean_copy_bytes"], 0)
                self.assertGreaterEqual(step["host_seconds"], step["blocked_seconds"])
                self.assertGreaterEqual(step["blocked_seconds"], 0)
                self.assertEqual(step["stall_seconds"], 0)
                prefill = run["counters_prefill"]
                self.assertLessEqual(prefill["copies_h2d"], counters["copies_h2d"])
                self.assertGreater(stats["host_seconds"], 0)

    def test_a_pinned_sdpa_kernel(self):
        """``sdpa_backend`` pins one kernel for the whole generation (the CPU
        runs the math kernel); the tokens do not change."""
        pinned = self.run_ok(tiny("B2", attn="sdpa", sdpa_backend="math"))["runs"][0]
        free = self.run_ok(tiny("B2", attn="sdpa"))["runs"][0]
        self.assertEqual(pinned["tokens_sha256"], free["tokens_sha256"])
        with self.assertRaises(ValueError):
            tiny("B2", sdpa_backend="fastest")

    def test_pinned_kernel_expands_kv_heads_first(self):
        """With a kernel pinned, Transformers must not ask SDPA for GQA (only
        flash takes it); the patch is undone after the generation."""
        from proj21_hf.bench import _sdpa_kernel
        from transformers.integrations import sdpa_attention

        original = sdpa_attention.use_gqa_in_sdpa
        with _sdpa_kernel(tiny("B2", attn="sdpa", sdpa_backend="math")):
            self.assertFalse(sdpa_attention.use_gqa_in_sdpa(None, torch.zeros(1), torch.zeros(1)))
        self.assertIs(sdpa_attention.use_gqa_in_sdpa, original)
        with _sdpa_kernel(tiny("B2", attn="sdpa")):  # "auto" changes nothing
            self.assertIs(sdpa_attention.use_gqa_in_sdpa, original)

    def test_errors_are_reported_not_raised(self):
        row = run_point(tiny("B3", resident="7,8"))  # layers outside the model
        self.assertEqual(row["outcome"], "error")
        self.assertIn("outside", row["error"])

    def test_mask_sizes_take_a_length_or_cache_positions(self):
        """Transformers 5 passes the query length, 4.5x the query's cache positions."""
        from proj21_hf.bench import build_model, make_kv_cache

        point = tiny("B1")
        cache, _, _ = make_kv_cache(point, build_model(point))
        layer = cache.layers[0]
        layer.update(torch.zeros(1, 2, 5, 8), torch.zeros(1, 2, 5, 8))
        self.assertEqual(layer.get_mask_sizes(3), (8, 0))
        self.assertEqual(layer.get_mask_sizes(torch.arange(5, 8)), (8, 0))
        cache.release()

    def test_resident_specs(self):
        self.assertEqual(resident_layers("spread:2", 4), (1, 3))
        self.assertEqual(resident_layers("first:2", 4), (0, 1))
        self.assertEqual(resident_layers("last:2", 4), (2, 3))
        self.assertEqual(resident_layers("3,1,1", 4), (1, 3))
        self.assertEqual(resident_layers("", 4), ())
        for bad in ("spread:5", "middle:1", "4"):
            with self.assertRaises(ValueError):
                resident_layers(bad, 4)
        with self.assertRaises(ValueError):
            Point(method="B2", model="tiny", prompt=8, new=1, resident="first:1")

    def test_capacity_search(self):
        def probe(limit):
            return lambda length: "ok" if length <= limit else "oom"

        ladder = search_capacity(probe(37), start=8, step=8, limit=64, refine=2)
        self.assertEqual((ladder.verified, ladder.failed), (36, 38))
        self.assertEqual([n for n, _ in ladder.probes], [8, 16, 24, 32, 40, 34, 36, 38, 36])
        ladder = search_capacity(probe(100), start=8, step=8, limit=64)
        self.assertEqual((ladder.verified, ladder.failed), (64, None))
        ladder = search_capacity(probe(4), start=8, step=8, limit=64, refine=2)
        self.assertEqual((ladder.verified, ladder.failed), (4, 6))
        flaky = iter(["ok", "ok", "oom", "oom"])
        ladder = search_capacity(lambda n: next(flaky), start=8, step=8, limit=64)
        self.assertEqual(ladder.verified, None)  # the largest success did not repeat


CONFIG = """
[defaults]
model = "tiny"
new = 3
block_tokens = 4
dtype = "float32"
attn = "eager"
device = "cpu"

[phases.mini]
[[phases.mini.points]]
method = ["native", "B2"]
prompt = 24
chunk = [8, 16]

[phases.cap]
[[phases.cap.points]]
method = "B3"
resident = "spread:1"
chunk = 8
start = 16
step = 16
limit = 32
"""


@unittest.skipUnless(HAS_HF, "needs torch and Transformers")
class Script(unittest.TestCase):
    def run_script(self, *args):
        paths = [str(ROOT / "src")] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(paths)}
        done = subprocess.run([sys.executable, str(ROOT / "scripts" / "b3_bench.py"), *args],
                              capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        return done.stdout

    def test_sweep_and_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "bench.toml"
            config.write_text(CONFIG, encoding="utf-8")
            out = Path(folder) / "sweep.jsonl"
            self.run_script("sweep", "--config", str(config), "--phase", "mini", "--output", str(out))
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([(r["point"]["method"], r["point"]["chunk"]) for r in rows],
                             [("native", 8), ("native", 16), ("B2", 8), ("B2", 16)])
            self.assertTrue(all(r["outcome"] == "ok" and r["phase"] == "mini" for r in rows))
            self.assertTrue(all(r["manifest"]["config_sha256"] for r in rows))
            by_chunk = {}
            for r in rows:
                by_chunk.setdefault(r["point"]["chunk"], set()).add(r["runs"][0]["tokens_sha256"])
            self.assertTrue(all(len(h) == 1 for h in by_chunk.values()))
            table = self.run_script("cost", "--results", str(out))
            self.assertEqual(len(table.splitlines()), 3)  # header and the two B2 points
            out = Path(folder) / "cap.jsonl"
            self.run_script("capacity", "--config", str(config), "--phase", "cap", "--output", str(out))
            rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
            probes = [r for r in rows if r.get("probe")]
            self.assertEqual([r["point"]["prompt"] for r in probes], [16, 32, 32])
            self.assertEqual(rows[-1]["capacity"]["verified"], 32)


if __name__ == "__main__":
    unittest.main()
