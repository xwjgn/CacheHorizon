import io
import json
from pathlib import Path
import tempfile
import unittest

from proj21_core.trace import (
    TieredCache, TraceRequest, TieredLRU, intern_prefix_keys, iter_trace, iter_workload, load_trace,
    prefix_keys, replay, replay_tiers,
)

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "samples" / "qwen_traceA_head1000.jsonl"
V4_NAMESPACE = "qwen-traceA-layout-unverified"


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



def write_rows(folder, rows):
    path = Path(folder) / "trace.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in rows))
    return path


class StreamingAndInterning(unittest.TestCase):
    def test_iter_trace_matches_load_trace_on_the_sample(self):
        self.assertEqual(list(iter_trace(SAMPLE)), load_trace(SAMPLE))

    def test_iter_trace_refuses_unsorted_files(self):
        rows = [
            {"chat_id": 1, "timestamp": 2, "input_length": 16, "hash_ids": [1]},
            {"chat_id": 2, "timestamp": 1, "input_length": 16, "hash_ids": [2]},
        ]
        with tempfile.TemporaryDirectory() as folder:
            path = write_rows(folder, rows)
            with self.assertRaises(ValueError):
                list(iter_trace(path))
            self.assertEqual(len(load_trace(path)), 2)

    def test_iter_workload_carries_output_length_separately(self):
        rows = [{"chat_id": 1, "timestamp": 0, "input_length": 16, "hash_ids": [1],
                 "output_length": 7, "turn": 2}]
        with tempfile.TemporaryDirectory() as folder:
            (request, output), = list(iter_workload(write_rows(folder, rows)))
        self.assertEqual(output, 7)
        self.assertEqual(request.turn, 2)
        self.assertFalse(hasattr(request, "output_length"))

    def test_interned_ids_follow_prefix_identity(self):
        requests = [TraceRequest("1", 0, 48, ("a", "b", "c"), "text"),
                    TraceRequest("2", 1, 48, ("a", "b", "x"), "text"),
                    TraceRequest("3", 2, 32, ("z", "b"), "text")]
        ids = intern_prefix_keys(requests, "model")
        self.assertEqual(list(ids[0][:2]), list(ids[1][:2]))
        self.assertNotEqual(ids[0][2], ids[1][2])
        self.assertNotEqual(ids[2][1], ids[0][1])  # same block after a different prefix
        self.assertEqual(sorted({i for row in ids for i in row}), list(range(6)))


class PolicyReplay(unittest.TestCase):
    def test_lru_replay_reproduces_v4(self):
        requests = load_trace(SAMPLE)
        expected = replay(requests, (256, 1024, 4096), V4_NAMESPACE, warmup=100)
        keys = intern_prefix_keys(requests, V4_NAMESPACE)
        for kwargs in ({}, {"keys": keys}):
            got = replay_tiers(requests, (256, 1024, 4096), "lru", V4_NAMESPACE, warmup=100, **kwargs)
            for field in expected:
                if field != "policy":
                    self.assertEqual(got[field], expected[field], field)
        self.assertAlmostEqual(expected["prefix_reuse_ratio"], 0.21314254427527535)

    def test_every_policy_keeps_tiers_exclusive(self):
        rng = __import__("random").Random(3)
        for policy in ("lru", "lfu", "arc"):
            cache = TieredCache((2, 3, 4), policy)
            for _ in range(2000):
                cache.admit(rng.randrange(15))
                held = [key for tier in cache.tiers for key in tier.keys()]
                self.assertEqual(len(held), len(set(held)))
                for tier, capacity in zip(cache.tiers, (2, 3, 4)):
                    self.assertLessEqual(len(tier), capacity)

    def test_hook_reports_sources_and_ssd_writes(self):
        seen = []
        request = TraceRequest("1", 0, 48, ("a", "b", "c"), "text")
        other = TraceRequest("2", 1, 48, ("d", "e", "f"), "text")
        result = replay_tiers([request, other, request], (1, 1, 4), "lru", "model",
                              on_request=lambda i, r, tiers, writes: seen.append((i, tiers, writes)))
        self.assertEqual(seen[0], (0, [], 1))  # a -> GPU -> CPU -> SSD
        self.assertEqual(seen[2][1], [2, 2, 2])
        self.assertEqual(sum(w for _, _, w in seen),
                         result["logical_cache_operations"]["demote_from_cpu_model"])
        self.assertEqual(result["by_turn"]["unknown"]["requests"], 3)

    def test_ssd_writes_follow_zero_capacity_tiers(self):
        request = TraceRequest("1", 0, 64, ("a", "b", "c", "d"), "text")
        for capacities, expected in (((1, 0, 5), 3), ((1, 1, 0), 0), ((0, 0, 5), 4)):
            writes = []
            replay_tiers([request], capacities, "lru", "m",
                         on_request=lambda i, r, tiers, w: writes.append(w))
            self.assertEqual(writes, [expected], capacities)

    def test_suffix_first_keeps_ancestors(self):
        request = TraceRequest("1", 0, 48, ("a", "b", "c"), "text")
        prefix = replay_tiers([request, request], (2, 0, 0), "lru", "m", warmup=1)
        suffix = replay_tiers([request, request], (2, 0, 0), "lru", "m", warmup=1,
                              admit_order="suffix_first")
        self.assertEqual(prefix["reused_prefix_blocks"], 0)
        self.assertEqual(suffix["reused_prefix_blocks"], 2)

    def test_argument_checks(self):
        request = TraceRequest("1", 0, 16, ("a",), "text")
        with self.assertRaises(ValueError):
            replay_tiers([request], (1, 1, 1), "lru", "m", admit_order="random")
        with self.assertRaises(ValueError):
            replay_tiers([request], (1, 1, 1), "lru", "m", keys=[])
        with self.assertRaises(ValueError):
            TieredCache((1, 1), "lru")
        with self.assertRaises(ValueError):
            TieredCache((1, 1, 1), ("lru", "arc"))


if __name__ == "__main__":
    unittest.main()
