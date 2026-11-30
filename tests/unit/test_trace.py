import io
import json
from pathlib import Path
import tempfile
import unittest

from proj21_core.trace import TraceRequest, TieredLRU, load_trace, prefix_keys, replay


class TraceSemantics(unittest.TestCase):
    def test_same_suffix_after_different_prefix_is_not_reusable(self):
        left = list(prefix_keys(["a", "shared"], "model-a"))
        right = list(prefix_keys(["b", "shared"], "model-a"))
        self.assertNotEqual(left[1], right[1])
        self.assertNotEqual(left[0], list(prefix_keys(["a"], "model-b"))[0])

    def test_a_missing_first_block_stops_prefix_reuse(self):
        first = TraceRequest("1", 0, 32, ("a", "b"), "text")
        result = replay([first, first], (1, 0, 0), "model")
        self.assertEqual(result["reused_prefix_blocks"], 0)

    def test_reuse_can_cross_tiers_without_duplicate_ownership(self):
        request = TraceRequest("1", 0, 48, ("a", "b", "c"), "text")
        result = replay([request, request], (1, 1, 1), "model", warmup=1)
        self.assertEqual(result["reused_prefix_blocks"], 3)
        self.assertEqual(result["prefix_hit_sources"], {"ssd_model": 1, "cpu_model": 1, "gpu_model": 1})
        cache = TieredLRU((1, 1, 1))
        for key in ["a", "b", "c", "a", "d"]:
            cache.admit(key)
        held = [key for pool in cache.pools for key in pool]
        self.assertEqual(len(held), len(set(held)))
        self.assertEqual(len(held), 3)

    def test_zero_capacity_control_keeps_nothing(self):
        request = TraceRequest("1", 0, 16, ("a",), "text")
        result = replay([request, request], (0, 0, 0), "model")
        self.assertEqual(result["reused_prefix_blocks"], 0)
        self.assertEqual(sum(result["final_occupancy"].values()), 0)

    def test_partial_blocks_and_future_output_do_not_enter_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            rows = [
                {"chat_id": 1, "timestamp": 2, "input_length": 17, "hash_ids": [8, 9], "output_length": 500},
                {"chat_id": 2, "timestamp": 1, "input_length": 16, "hash_ids": [8], "output_length": 0},
            ]
            path.write_text("\n".join(json.dumps(x) for x in rows))
            requests = load_trace(path)
        self.assertEqual([r.timestamp for r in requests], [1, 2])
        self.assertEqual(requests[1].block_hashes, ("8",))
        self.assertFalse(hasattr(requests[1], "output_length"))
        output = io.StringIO()
        result = replay(requests, (4, 4, 4), "model", events=output)
        self.assertEqual(result["excluded_partial_input_tokens"], 1)
        self.assertEqual(len(output.getvalue().splitlines()), 2)


if __name__ == "__main__":
    unittest.main()
