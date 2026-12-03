"""Correctness, ownership and the byte budget of the direct attention gather."""
from dataclasses import replace
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HAS_HF = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
if HAS_HF:
    import torch
    from proj21_hf.bench import Point, make_kv_cache
    from proj21_hf.single_gather import gather_kv
    from tests.integration.hf.driver import check_master, drive


@unittest.skipUnless(HAS_HF, "needs torch and transformers")
class SingleGather(unittest.TestCase):
    def test_views_tails_and_independent_outputs(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            parts = []
            for length in (1, 4, 2):
                data = torch.arange(5 * 2 * 2 * 3 * 16).reshape(5, 2, 2, 3, 16)
                parts.append((data + 101 * length).to(dtype)[1:1 + min(length, 4), ..., ::2])
                with self.subTest(dtype=dtype, blocks=len(parts)):
                    rows = torch.cat(parts)
                    expected = [rows[:, i].permute(1, 2, 0, 3).contiguous() for i in (0, 1)]
                    actual = gather_kv(parts)
                    for found, want in zip(actual, expected, strict=True):
                        self.assertTrue(found.is_contiguous())
                        self.assertTrue(torch.equal(found.view(torch.uint8), want.view(torch.uint8)))
                    for part in parts:
                        self.assertTrue(all(value.untyped_storage().data_ptr() != part.untyped_storage().data_ptr()
                                            for value in actual))
                    actual[0].fill_(0)
                    self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_tiered_update_master_and_reuse(self):
        config = SimpleNamespace(head_dim=8, num_hidden_layers=3, num_key_value_heads=2, num_attention_heads=4)
        point = Point("B3", "tiny", 10, 2, chunk=4, block_tokens=4, device="cpu", dtype="float32",
                      single_gather=True)
        for level in ("B0", "B1", "B2", "B3"):
            with self.subTest(level=level):
                p = replace(point, method=level, resident="1" if level == "B3" else "")
                cache, info, _ = make_kv_cache(p, SimpleNamespace(config=config))
                try:
                    self.assertEqual(info["gather_bytes"], 11 * 2 * 2 * 8 * 4)
                    with patch("proj21_hf.cache.gather_kv", wraps=gather_kv) as called:
                        for seed in range(2):
                            history = drive(self, cache, [(range(3), n) for n in (1, 5, 4, 1)], seed=seed)
                            check_master(self, cache, history)
                            cache.release()
                            cache.allocator.check_invariants()
                        self.assertEqual(called.call_count, 24)
                finally:
                    cache.release()

    def test_optional_mode_defaults_and_rejects_stock_hf(self):
        self.assertFalse(Point("native", "tiny", 3, 1).single_gather)
        for method in ("native", "offloaded"):
            with self.assertRaisesRegex(ValueError, "tiered"):
                Point(method, "tiny", 3, 1, single_gather=True)

    def test_benchmark_oom_records_the_failing_operation(self):
        from proj21_hf.bench import run_point

        def failed_allocation():
            raise torch.OutOfMemoryError("test allocation")

        def forward(depth):
            return forward(depth - 1) if depth else failed_allocation()

        p = Point("B3", "tiny", 8, 2, device="cpu")
        with patch("proj21_hf.bench.build_model", side_effect=lambda _: forward(40)):
            result = run_point(p)
        self.assertEqual(result["outcome"], "oom")
        self.assertEqual(result["runs"], [])
        self.assertIn("in failed_allocation", result["traceback"])
