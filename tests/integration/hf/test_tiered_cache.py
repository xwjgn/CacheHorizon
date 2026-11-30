"""Mode B levels B0 and B1 against stock HF on tiny random models (CPU, fp32).

Runs only in environment B (torch 2.9.1, Transformers 5.24.1); skipped
elsewhere. Same setup as ``probes_hf``: tiny Llama and dense Qwen3, 3 layers,
4 query / 2 KV heads, head_dim 8, prompt 19 tokens, 6 new tokens, greedy,
eager attention, fixed seeds, no downloads.

DEVELOPMENT.md section 5.2, first tier: against stock ``DynamicCache`` with
the same chunking, logits of every step, generated tokens and the final KV
(read back from the CPU master copy) must be bit-identical; B1 and B2 must be
bit-identical to B0 (B2 on the CPU emulation of asynchronous slots, where a
copy runs only when waited for, or at the next poll), and so must B3 with the
same chunking. Second tier: whole prefill vs chunked within the probe's fp32
tolerance, which is also how B3's chosen chunk size is accepted.
"""

import importlib.util
import os
import unittest

HAS_HF = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))

if HAS_HF:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    import transformers
    from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

    from proj21_core.tiers import Tier
    from proj21_hf.cache import TieredCache, TieredCacheError, build_allocator
    from proj21_hf.residency import Geometry, choose, gather_bytes, make_cache, traffic
    from tests.integration.hf.driver import resident_bytes_in_use

PROMPT = 19
PREFIX = 6
CHUNK = 7
NEW = 6
BLOCK = 4
ATOL, RTOL = 1e-6, 1e-5
SEED = 314159
MIB = 1024 * 1024


def model_factory(name):
    torch.manual_seed(SEED)
    shared = dict(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                  max_position_embeddings=128, attention_dropout=0.0, bos_token_id=1,
                  pad_token_id=0, eos_token_id=None, use_cache=True)
    if name == "llama":
        config, cls = LlamaConfig(**shared), LlamaForCausalLM
    else:
        config, cls = Qwen3Config(**shared, use_sliding_window=False), Qwen3ForCausalLM
    config._attn_implementation = "eager"
    return cls(config).eval().to(device="cpu", dtype=torch.float32)


ENV_B = HAS_HF and transformers.__version__ == "5.24.1"


@unittest.skipUnless(ENV_B, "needs environment B: torch and Transformers 5.24.1 (the audited version)")
class TieredCacheNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        generator = torch.Generator(device="cpu").manual_seed(SEED + 1)
        cls.input_ids = torch.randint(3, 97, (1, PROMPT), generator=generator)
        cls.models = {name: model_factory(name) for name in ("llama", "qwen3")}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def run_generate(self, model, kind, chunk, prefix, level="B0", block=BLOCK, run_on_poll=False,
                     resident=(), cache=None):
        """One generation; returns (output, cache, allocator or None, forward input lengths)."""
        layers = model.config.num_hidden_layers
        allocator = None
        if cache is not None:
            allocator = cache.allocator
        elif kind == "native":
            cache = DynamicCache(config=model.config)
        else:
            two = level in ("B2", "B3")
            allocator = build_allocator(cpu_bytes=MIB, slot_bytes=(128 if two else 64) * 1024, device="cpu",
                                        slab_bytes=64 * 1024, slots=2 if two else 1, asynchronous=two,
                                        run_on_poll=run_on_poll, resident_bytes=64 * 1024 * len(resident))
            cache = TieredCache(layers, allocator, level=level, block_tokens=block, model="tiny",
                                resident=resident)
        calls = []

        def observe(module, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            calls.append((int(ids.shape[-1]), kwargs.get("cache") is cache))

        hook = model.register_forward_pre_hook(observe, with_kwargs=True)
        ids = self.input_ids
        try:
            with torch.inference_mode():
                if prefix:
                    model(input_ids=ids[:, :prefix], attention_mask=torch.ones_like(ids[:, :prefix]),
                          cache=cache, use_cache=True, return_dict=True)
                output = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), cache=cache,
                    cache_implementation=None, prefill_chunk_size=chunk, disable_compile=True,
                    use_cache=True, do_sample=False, num_beams=1, max_new_tokens=NEW,
                    return_dict_in_generate=True, output_logits=True, eos_token_id=None,
                    pad_token_id=0)
        finally:
            hook.remove()
        self.assertIs(output.cache, cache)
        self.assertTrue(all(same for _, same in calls))
        return output, cache, allocator, [n for n, _ in calls]

    @staticmethod
    def kv(cache):
        if isinstance(cache, TieredCache):
            return [layer.master() for layer in cache.layers]
        return [(layer.keys, layer.values) for layer in cache.layers]

    def assert_identical(self, a, b):
        out_a, cache_a = a[0], a[1]
        out_b, cache_b = b[0], b[1]
        self.assertTrue(torch.equal(out_a.sequences, out_b.sequences))
        self.assertEqual(len(out_a.logits), NEW)
        for la, lb in zip(out_a.logits, out_b.logits):
            self.assertTrue(torch.equal(la, lb), f"max diff {float((la - lb).abs().max())}")
        for (ka, va), (kb, vb) in zip(self.kv(cache_a), self.kv(cache_b)):
            self.assertEqual(ka.shape, kb.shape)
            self.assertTrue(torch.equal(ka, kb))
            self.assertTrue(torch.equal(va, vb))

    def finish(self, run):
        """After ``flush`` every layer slot is empty (B0/B1: already between
        forwards); releasing frees everything."""
        _, cache, allocator, _ = run
        if cache.level in ("B0", "B1"):
            self.assertEqual(allocator.backend(Tier.GPU).usage().allocated_bytes, 0)
        cache.flush()
        allocator.check_invariants()
        self.assertEqual(allocator.backend(Tier.GPU).usage().allocated_bytes, resident_bytes_in_use(cache))
        expected = PROMPT + NEW - 1
        self.assertEqual([layer.get_seq_length() for layer in cache.layers], [expected] * 3)
        cache.release()
        allocator.check_invariants()
        self.assertEqual(len(allocator.table), 0)
        self.assertEqual(allocator.backend(Tier.CPU).usage().allocated_bytes, 0)

    def test_b0_matches_stock_hf_bit_for_bit(self):
        for name, model in self.models.items():
            for prefix in (0, PREFIX):
                for chunk in (None, CHUNK):
                    with self.subTest(model=name, prefix=prefix, chunk=chunk):
                        native = self.run_generate(model, "native", chunk, prefix)
                        b0 = self.run_generate(model, "tiered", chunk, prefix, "B0")
                        self.assertEqual(b0[3], native[3])  # same forward input lengths
                        self.assert_identical(native, b0)
                        self.finish(b0)

    def test_b1_matches_b0_and_writes_back_only_new_tokens(self):
        for name, model in self.models.items():
            for prefix in (0, PREFIX):
                with self.subTest(model=name, prefix=prefix):
                    b0 = self.run_generate(model, "tiered", CHUNK, prefix, "B0")
                    b1 = self.run_generate(model, "tiered", CHUNK, prefix, "B1")
                    self.assert_identical(b0, b1)
                    layer = b1[1].layers[0]
                    total = PROMPT + NEW - 1
                    # B1 writes each token back exactly once; B0 rewrites the layer every step.
                    self.assertEqual(b1[1].stats().writeback_bytes, 3 * total * layer.bytes_per_token)
                    self.assertGreater(b0[1].stats().writeback_bytes, 2 * b1[1].stats().writeback_bytes)
                    self.assertEqual(b0[1].stats().load_bytes, b1[1].stats().load_bytes)
                    self.finish(b0)
                    self.finish(b1)

    def test_b2_matches_b0_bit_for_bit(self):
        for name, model in self.models.items():
            for prefix in (0, PREFIX):
                for chunk in (None, CHUNK):
                    for run_on_poll in (False, True):
                        with self.subTest(model=name, prefix=prefix, chunk=chunk, run_on_poll=run_on_poll):
                            b0 = self.run_generate(model, "tiered", chunk, prefix, "B0")
                            b2 = self.run_generate(model, "tiered", chunk, prefix, "B2",
                                                   run_on_poll=run_on_poll)
                            self.assertEqual(b2[3], b0[3])
                            self.assert_identical(b0, b2)
                            self.finish(b0)
                            self.finish(b2)

    def test_b2_moves_what_b1_moves_and_prefetches(self):
        model = self.models["qwen3"]
        b1 = self.run_generate(model, "tiered", CHUNK, PREFIX, "B1")
        b2 = self.run_generate(model, "tiered", CHUNK, PREFIX, "B2")
        b2[1].flush()
        one, two = b1[1].stats(), b2[1].stats()
        self.assertEqual((two.load_bytes, two.writeback_bytes), (one.load_bytes, one.writeback_bytes))
        self.assertEqual(two.prefetch_bytes, two.load_bytes)  # every load was prefetched
        layer = b2[1].layers[0]
        self.assertEqual(two.wasted_prefetch_bytes, (PROMPT + NEW - 1) * layer.bytes_per_token)
        self.finish(b1)
        self.finish(b2)

    def test_b3_matches_b0_bit_for_bit(self):
        for name, model in self.models.items():
            for chunk in (None, CHUNK):
                for resident in ((1,), (0, 2), (0, 1, 2), ()):
                    with self.subTest(model=name, chunk=chunk, resident=resident):
                        b0 = self.run_generate(model, "tiered", chunk, PREFIX, "B0")
                        b3 = self.run_generate(model, "tiered", chunk, PREFIX, "B3", resident=resident)
                        self.assertEqual(b3[3], b0[3])
                        self.assert_identical(b0, b3)
                        self.finish(b0)
                        self.finish(b3)

    def test_b3_plan_end_to_end(self):
        """``residency.choose`` picks (resident set, chunk) for a budget; the run
        moves exactly the predicted bytes, matches stock HF with the same
        chunking bit for bit and whole-prompt prefill within tolerance."""
        model = self.models["llama"]
        geometry = Geometry(layers=3, bytes_per_token=2 * 1 * 2 * 8 * 4, block_tokens=BLOCK)
        layer = 6 * geometry.block_bytes  # 24 tokens in blocks of 4
        gather = gather_bytes(geometry, PROMPT, NEW)
        budgets = {4: 3 * layer + gather, CHUNK: 2 * layer + gather, PROMPT: 2 * layer + gather - 1}
        plan = choose(geometry, PROMPT, NEW, budgets)
        self.assertEqual((plan.chunk, plan.resident), (4, (2,)))  # 4 + one resident beats 7 + none
        self.assertLess(plan.traffic.total, traffic(geometry, PROMPT, NEW, CHUNK, 0).total)
        for run_on_poll in (False, True):
            with self.subTest(run_on_poll=run_on_poll):
                cache = make_cache(plan, geometry, device="cpu", slab_bytes=64 * 1024, run_on_poll=run_on_poll)
                b3 = self.run_generate(model, "tiered", plan.chunk, 0, cache=cache)
                cache.flush()
                stats = cache.stats()
                self.assertEqual((stats.load_bytes, stats.writeback_bytes), (plan.traffic.h2d, plan.traffic.d2h))
                self.assertEqual(cache.slots.usage().capacity_bytes, plan.buffer_bytes)
                self.assertEqual(plan.gpu_bytes, plan.buffer_bytes + gather)
                same = self.run_generate(model, "native", plan.chunk, 0)
                self.assert_identical(same, b3)  # first tier: same chunking
                whole = self.run_generate(model, "native", None, 0)
                self.assertTrue(torch.equal(whole[0].sequences, b3[0].sequences))
                for a, b in zip(whole[0].logits, b3[0].logits):  # second tier: changed chunk
                    self.assertTrue(torch.allclose(a, b, atol=ATOL, rtol=RTOL))
                self.finish(b3)

    def test_whole_prefill_vs_chunked_within_tolerance(self):
        for name, model in self.models.items():
            with self.subTest(model=name):
                whole = self.run_generate(model, "native", None, 0)
                chunked = self.run_generate(model, "tiered", CHUNK, 0, "B1")
                self.assertTrue(torch.equal(whole[0].sequences, chunked[0].sequences))
                for a, b in zip(whole[0].logits, chunked[0].logits):
                    self.assertTrue(torch.allclose(a, b, atol=ATOL, rtol=RTOL))
                self.finish(chunked)

    def test_block_size_does_not_change_results(self):
        model = self.models["llama"]
        reference = self.run_generate(model, "tiered", CHUNK, 0, "B1", block=1)
        for level in ("B1", "B2", "B3"):
            for block in (3, 7, 64):
                with self.subTest(level=level, block=block):
                    other = self.run_generate(model, "tiered", CHUNK, 0, level, block=block,
                                              resident=(1,) if level == "B3" else ())
                    self.assert_identical(reference, other)
                    self.finish(other)
        self.finish(reference)

    def test_slot_too_small_is_reported(self):
        model = self.models["llama"]
        allocator = build_allocator(cpu_bytes=MIB, slot_bytes=1024, device="cpu", slab_bytes=64 * 1024)
        cache = TieredCache(3, allocator, block_tokens=BLOCK)
        with self.assertRaises(TieredCacheError), torch.inference_mode():
            model(input_ids=self.input_ids, attention_mask=torch.ones_like(self.input_ids),
                  cache=cache, use_cache=True)
        cache.release()  # after an error the cache is released; nothing leaks
        allocator.check_invariants()
        self.assertEqual(len(allocator.table), 0)
        self.assertEqual(allocator.backend(Tier.GPU).usage().allocated_bytes, 0)

    def test_full_cpu_tier_leaves_nothing_in_flight(self):
        """The write-back runs out of CPU space after submitting some copies."""
        for level in ("B0", "B1"):
            with self.subTest(level=level):
                allocator = build_allocator(cpu_bytes=64 * 1024, slot_bytes=128 * 1024, device="cpu",
                                            slab_bytes=64 * 1024)
                cache = TieredCache(1, allocator, level=level, block_tokens=4)
                keys = torch.randn(1, 2, 520, 8)  # 130 blocks of 512 bytes; the CPU holds 128
                with self.assertRaises(TieredCacheError):
                    cache.layers[0].update(keys, keys.clone())
                self.assertEqual(allocator.table.transfers(), [])
                cache.release()
                allocator.check_invariants()
                self.assertEqual(len(allocator.table), 0)
                for tier in (Tier.CPU, Tier.GPU):
                    self.assertEqual(allocator.backend(tier).usage().allocated_bytes, 0)


if __name__ == "__main__":
    unittest.main()
