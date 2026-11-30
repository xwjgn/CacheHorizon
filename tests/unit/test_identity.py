import json
from pathlib import Path
import unittest

from proj21_core import trace
from proj21_core.identity import (
    BlockHandle, HandleTable, Namespace, SlotGenerations, StaleHandleError, chain_key, prefix_keys,
)

ROOT = Path(__file__).resolve().parents[2]


def namespace(**overrides):
    fields = dict(model="Qwen/Qwen3-0.6B", weights_revision="rev-a", tokenizer="qwen3@rev-a",
                  kv_dtype="bfloat16", kv_layout="vllm.paged", block_tokens=16)
    fields.update(overrides)
    return Namespace(**fields)


class NamespaceIdentity(unittest.TestCase):
    def test_every_field_separates_namespaces(self):
        base = namespace()
        variants = [
            namespace(model="Qwen/Qwen3-4B-Instruct-2507"), namespace(weights_revision="rev-b"),
            namespace(tokenizer="qwen3@rev-b"), namespace(kv_dtype="float16"),
            namespace(kv_layout="hf.layer"), namespace(block_tokens=32),
            namespace(cache_group="1"), namespace(layer=0), namespace(extras={"lora": "a"}),
        ]
        keys = {base.key} | {v.key for v in variants}
        self.assertEqual(len(keys), len(variants) + 1)
        self.assertTrue(all(v != base for v in variants))

    def test_key_is_stable_and_extras_order_free(self):
        a = namespace(extras={"lora": "x", "rope": "yarn"})
        b = namespace(extras=(("rope", "yarn"), ("lora", "x")))
        self.assertEqual(a, b)
        self.assertEqual(a.key, b.key)
        self.assertEqual(hash(a), hash(b))
        self.assertTrue(a.key.startswith("ns1:"))
        self.assertEqual(json.loads(a.canonical())["extras"], [["lora", "x"], ["rope", "yarn"]])

    def test_invalid_namespaces_are_rejected(self):
        for bad in (dict(model=""), dict(block_tokens=0), dict(block_tokens=True),
                    dict(layer=-1), dict(extras=(("a", "1"), ("a", "2"))), dict(extras={"": "x"})):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                namespace(**bad)

    def test_with_layer_and_from_mapping(self):
        base = namespace()
        layer3 = base.with_layer(3)
        self.assertEqual(layer3.layer, 3)
        self.assertNotEqual(layer3.key, base.key)
        self.assertEqual(layer3.with_layer(None), base)
        table = {"model": "Qwen/Qwen3-0.6B", "weights_revision": "rev-a", "tokenizer": "qwen3@rev-a",
                 "kv_dtype": "bfloat16", "kv_layout": "vllm.paged", "block_tokens": 16,
                 "cache_group": 0, "extras": {"salt": "s"}}
        self.assertEqual(Namespace.from_mapping(table), namespace(extras={"salt": "s"}))
        with self.assertRaises(ValueError):
            Namespace.from_mapping({**table, "typo": 1})


class PrefixChain(unittest.TestCase):
    # Keys produced by the v4 validation package's trace.prefix_keys before the move.
    GOLDEN = [
        "3919b56050439a16df9f566d28b76c258a927ecd3da4eadb0ce4d34c61f6bb5b",
        "581b968710acc92f1e3c0436af3df8fe6db801a96fa24a0ad887f0fe988967ff",
        "69629170168b826a7e8c0f22fe03c3fd9661b986a0e476a65436c22c2e896405",
    ]

    def test_moved_prefix_keys_are_bit_identical(self):
        self.assertIs(trace.prefix_keys, prefix_keys)
        self.assertEqual(list(prefix_keys(["a", "b", 7], "model-a")), self.GOLDEN)

    def test_chain_key_composes_to_prefix_keys(self):
        parent = None
        for block_hash, expected in zip(["a", "b", 7], self.GOLDEN):
            parent = chain_key(parent, block_hash, "model-a")
            self.assertEqual(parent, expected)

    def test_namespace_object_seeds_the_chain(self):
        ns = namespace()
        self.assertEqual(list(prefix_keys(["a"], ns)), list(prefix_keys(["a"], ns.key)))
        self.assertNotEqual(list(prefix_keys(["a"], ns)), list(prefix_keys(["a"], ns.with_layer(0))))

    def test_v4_sample_replay_is_unchanged(self):
        expected = json.loads((ROOT / "results/validation_v4/trace_replay.json").read_text(encoding="utf-8"))
        requests = trace.load_trace(ROOT / "data/samples/qwen_traceA_head1000.jsonl")
        result = trace.replay(requests, (256, 1024, 4096), expected["namespace"], warmup=100)
        for field in ("reused_prefix_blocks", "eligible_complete_input_blocks", "prefix_hit_sources",
                      "logical_cache_operations", "final_occupancy"):
            self.assertEqual(result[field], expected[field], field)


class GenerationalHandles(unittest.TestCase):
    def test_reused_slot_gets_a_new_generation(self):
        table: HandleTable[str] = HandleTable()
        first = table.issue("ns", "a")
        self.assertEqual(table.get(first), "a")
        self.assertEqual(table.retire(first), "a")
        self.assertFalse(table.is_live(first))
        second = table.issue("ns", "b")
        self.assertEqual(second.index, first.index)
        self.assertEqual(second.generation, first.generation + 1)
        with self.assertRaises(StaleHandleError):
            table.get(first)
        with self.assertRaises(StaleHandleError):
            table.retire(first)
        self.assertEqual(table.get(second), "b")
        self.assertEqual(list(table.handles()), [second])
        self.assertEqual(len(table), 1)

    def test_namespace_is_part_of_the_handle(self):
        table: HandleTable[int] = HandleTable()
        handle = table.issue("ns-a", 1)
        forged = BlockHandle(handle.index, handle.generation, "ns-b")
        with self.assertRaises(StaleHandleError):
            table.get(forged)
        with self.assertRaises(StaleHandleError):
            table.get(BlockHandle(99, 0, "ns-a"))

    def test_external_slot_generations(self):
        slots = SlotGenerations()
        old = slots.tag(5)
        self.assertTrue(slots.is_current(old))
        slots.bump(5)
        self.assertFalse(slots.is_current(old))
        with self.assertRaises(StaleHandleError):
            slots.check(old)
        slots.check(slots.tag(5))
        self.assertTrue(slots.is_current(slots.tag(6)))
        with self.assertRaises(ValueError):
            slots.tag(-1)


if __name__ == "__main__":
    unittest.main()
