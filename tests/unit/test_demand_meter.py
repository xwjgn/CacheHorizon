"""Hand-calculated byte hit rates and two latency denominators for the HF demand observer."""
import unittest
from types import SimpleNamespace

from proj21_core.identity import BlockHandle

from proj21_hf.demand import DemandMeter, layer_demand


def block(start, end, current, publication=None):
    result = dict(start=start, end=end, valid_bytes=(end-start)*4, ready_tiers_at_demand=current)
    if publication is not None:
        result["used_gpu_load_published_at"] = publication
    return result


class DemandAccounting(unittest.TestCase):
    def test_partial_tail_resident_and_zero_history(self):
        meter = DemandMeter(prompt_tokens=6)
        meter.rows = [
            layer_demand(0, "prefill", False, 6, 0, 0.5, []),
            layer_demand(0, "decode", False, 1, 10, 17,
                         [block(0,4,["GPU","CPU"]), block(4,6,["SSD"],13)]),
            layer_demand(1, "decode", True, 1, 20, 22, [block(0,6,["GPU"])]),
        ]
        prefill, decode = meter.summary().values()
        self.assertIsNone(prefill["gpu_hit_ratio"])
        self.assertIsNone(prefill["mean_wait_s_per_layer_history_token"])
        self.assertEqual(prefill["mean_host_update_return_s"], 0.5)
        self.assertEqual(decode["demand_bytes"], 48)  # 2 layers * 6 valid tokens * 4 bytes
        self.assertEqual(decode["gpu_hit_bytes"], 40)  # 4 ready + 6 resident tokens
        self.assertAlmostEqual(decode["gpu_hit_ratio"], 10/12)
        self.assertEqual(decode["nearest_ready_bytes"], {"GPU":40,"SSD":8})
        self.assertEqual(decode["resident_hit_bytes"], 24)
        self.assertEqual(decode["mean_last_ready_wait_s_per_layer_update"], 1.5)
        self.assertEqual(decode["mean_wait_s_per_valid_byte"], 0.5)
        self.assertEqual(decode["mean_wait_s_per_layer_history_token"], 0.5)
        self.assertEqual(decode["mean_host_update_return_s"], 4.5)

    def test_missed_demand_without_publication_fails(self):
        with self.assertRaisesRegex(ValueError, "missing publication"):
            layer_demand(1, "prefill", False, 1, 5, 9, [block(0,3,["CPU"])])

    def test_unpublished_prefetch_and_unused_events_are_not_hits(self):
        meter = DemandMeter(4)
        # The used load completes at t=7 for the one demanded historical token.
        # A block from another layer and a wasted prefetch do not enter this demand.
        used = BlockHandle(0, 4, "test")
        unused = BlockHandle(1, 4, "test")
        info = SimpleNamespace(token_start=0, token_end=1, valid_bytes=4, current=lambda: ())
        allocator = SimpleNamespace(clock=lambda: 5.0, info=lambda handle: info)
        layer = SimpleNamespace(layer_index=0, length=4, resident=False, blocks=[used],
                                cache=SimpleNamespace(allocator=allocator))
        meter.begin(layer, 1)
        meter.used_load(1, used, 42)
        meter.used_load(0, unused, 99)
        meter.used_load(0, used, 7)
        meter.finish(8)
        row, = meter.rows
        self.assertEqual(row["gpu_hit_bytes"], 0)
        self.assertEqual(row["nearest_ready_bytes"], {"in_flight":4})
        self.assertEqual(row["last_ready_wait_s"], 2)
        self.assertEqual(row["update_return_s"], 3)
