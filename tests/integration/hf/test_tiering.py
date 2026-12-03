"""Mode B with heat monitoring and cold blocks on the SSD (proj21_hf.tiering).

Random KV through the layers (``driver.drive``, any torch) and a tiny Qwen3
through ``generate`` (environment B). The cache only moves bytes, so with
cold blocks spilled to an SSD file and staged back for every load, every
``update`` must still return exactly the KV it was given, and generation
must match stock ``DynamicCache`` bit for bit (DEVELOPMENT.md section 5.2,
first tier).
"""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_HF = HAS_TORCH and importlib.util.find_spec("transformers") is not None

if HAS_TORCH:
    import torch

    from proj21_core.hotness import HotnessMonitor
    from proj21_core.telemetry import Kind, Telemetry, read_events, summarize
    from proj21_core.tiers import Tier
    from proj21_hf.cache import TieredCache, TieredCacheError, build_allocator
    from proj21_hf.tiering import HotnessTiering, TieringConfig
    from proj21_storage.ssd_file import FaultPlan
    from tests.integration.hf.driver import check_master, drive

KIB = 1024
MIB = 1024 * KIB
ORDER = [0, 1, 2, 3]
SCHEDULE = [(ORDER, 7)] + [(ORDER, 1)] * 30   # a 7-token prefill, then 30 decode steps


def make(level, *, ssd=True, cpu_limit=12 * KIB, telemetry=None, faults=None, resident=None, layers=4,
         interval=4, slack_rows=1, ssd_workers=0):
    """A tiered cache with an SSD tier and a CPU budget far below its KV."""
    directory = tempfile.TemporaryDirectory()
    slots = 1 if level == "B1" else 2
    if resident is None:
        resident = (1,) if level == "B3" else ()
    options = {"faults": faults} if faults is not None else None
    alloc = build_allocator(cpu_bytes=MIB, slot_bytes=64 * KIB * slots, device="cpu", slab_bytes=64 * KIB,
                            slots=slots, resident_bytes=64 * KIB * len(resident), asynchronous=slots == 2,
                            ssd_path=Path(directory.name) / "kv.bin" if ssd else None, ssd_bytes=MIB,
                            ssd_options=options, ssd_workers=ssd_workers)
    tiering = HotnessTiering(TieringConfig(cpu_limit=cpu_limit, slack_rows=slack_rows, interval=interval),
                             telemetry=telemetry)
    cache = TieredCache(layers, alloc, level=level, block_tokens=4, tiering=tiering, resident=resident)
    return cache, tiering, directory


def close(cache, directory):
    alloc = cache.allocator
    cache.release()
    alloc.check_invariants()
    try:
        ssd = alloc.backend(Tier.SSD)
    except Exception:
        ssd = None
    if ssd is not None:
        assert ssd.usage().allocated_bytes == 0
        ssd.close()
    directory.cleanup()


@unittest.skipUnless(HAS_TORCH, "needs torch")
class ColdBlocksOnSsd(unittest.TestCase):
    def test_spilled_blocks_round_trip_bit_for_bit(self):
        for level in ("B1", "B2", "B3"):
            with self.subTest(level=level):
                cache, tiering, directory = make(level)
                history = drive(self, cache, SCHEDULE)
                stats = cache.stats()
                self.assertGreater(stats.spills, 0)
                self.assertGreater(stats.stages, 0)
                self.assertGreater(len(tiering.cold), 0)
                ssd = cache.allocator.backend(Tier.SSD).usage().allocated_bytes
                self.assertGreater(ssd, 0)
                cache.flush()  # staged copies are dropped: cold blocks live only on the SSD
                cache.allocator.check_invariants()
                for layer, block in tiering.cold:
                    handle = cache.tiered_layers[layer].blocks[block]
                    tiers = [r.tier for r in cache.allocator.info(handle).current()]
                    self.assertEqual(tiers, [Tier.SSD], (layer, block))
                self.assertLessEqual(cache.allocator.backend(Tier.CPU).usage().allocated_bytes, 12 * KIB)
                check_master(self, cache, history)
                # B3's resident layer never has a CPU or SSD copy
                for layer in cache.tiered_layers:
                    if layer.resident:
                        self.assertFalse(any(key[0] == layer.layer_index for key in tiering.cold))
                close(cache, directory)

    def test_background_disk_workers_restore_real_blocks(self):
        cache, tiering, directory = make("B2", ssd_workers=2)
        self.addCleanup(close, cache, directory)
        history = drive(self, cache, SCHEDULE)
        check_master(self, cache, history)
        cache.flush()
        stats = cache.stats()
        self.assertGreater(stats.spills, 0)
        self.assertGreater(stats.stages, 0)
        self.assertTrue(tiering.cold)
        for layer, block in tiering.cold:
            handle = cache.tiered_layers[layer].blocks[block]
            self.assertEqual([r.tier for r in cache.allocator.current(handle)], [Tier.SSD])

    def test_cold_blocks_are_the_oldest_spread_over_layers(self):
        cache, tiering, directory = make("B2")
        drive(self, cache, SCHEDULE)
        per_layer = {layer: sorted(b for l, b in tiering.cold if l == layer) for layer in ORDER}
        counts = {len(blocks) for blocks in per_layer.values()}
        self.assertLessEqual(max(counts) - min(counts), 1)          # round-robin over layers
        for blocks in per_layer.values():
            self.assertEqual(blocks, list(range(len(blocks))))      # oldest first
        plan = tiering.last_plan
        self.assertIsNotNone(plan)
        key = next(iter(tiering.cold))
        self.assertIn("density", plan.explain(key))
        close(cache, directory)

    def test_enough_cpu_means_no_ssd_traffic(self):
        cache, tiering, directory = make("B2", cpu_limit=None)
        drive(self, cache, SCHEDULE)
        stats = cache.stats()
        self.assertEqual((stats.spills, stats.stages, len(tiering.cold)), (0, 0, 0))
        self.assertEqual(cache.allocator.backend(Tier.SSD).usage().allocated_bytes, 0)
        close(cache, directory)

    def test_prefetch_only_submits_stages(self):
        """B2/B3: the next layer's cold blocks are staged without blocking the
        current update; the next layer's acquire waits for them (counted)."""
        for level in ("B2", "B3"):
            with self.subTest(level=level):
                cache, tiering, directory = make(level)
                engine = cache.engine
                stage, calls = engine.stage, []

                def recording(layer, blocks, **kwargs):
                    stage(layer, blocks, **kwargs)
                    left = sum(1 for p in engine._pending.values() if p.kind == "stage" and p.layer == layer)
                    calls.append((kwargs.get("wait", True), left))
                engine.stage = recording
                drive(self, cache, SCHEDULE)  # bit-exact through every update
                self.assertTrue(any(wait for wait, _ in calls))
                self.assertTrue(any(left for wait, left in calls if not wait))   # left in flight
                self.assertFalse(any(left for wait, left in calls if wait))      # waited for
                self.assertGreater(cache.stats().stages, 0)
                # with P1's SSD backend a stage runs in the next poll, usually
                # before the next layer asks: the wait can be zero here
                self.assertIn("stage_wait_seconds", tiering.layer_report(cache)[0])
                close(cache, directory)
        cache, tiering, directory = make("B1")  # B1 stages on demand and waits: counted
        drive(self, cache, SCHEDULE)
        self.assertGreater(cache.stats().stage_wait_seconds, 0.0)
        close(cache, directory)

    def test_no_poll_for_a_layer_without_cold_blocks(self):
        cache, tiering, directory = make("B2", cpu_limit=None)
        engine = cache.engine
        stage, poll, counts = engine.stage, engine.poll, {"inside": False, "polls": 0}

        def counting_poll():
            counts["polls"] += counts["inside"]
            poll()

        def counting_stage(layer, blocks, **kwargs):
            counts["inside"] = True
            try:
                stage(layer, blocks, **kwargs)
            finally:
                counts["inside"] = False
        engine.poll, engine.stage = counting_poll, counting_stage
        drive(self, cache, SCHEDULE)
        self.assertEqual(counts["polls"], 0)
        close(cache, directory)

    def test_failed_spill_leaves_the_block_warm(self):
        cache, tiering, directory = make("B2", faults=FaultPlan(eio_calls=frozenset({1, 2, 3})))
        history = drive(self, cache, SCHEDULE)
        cache.flush()
        cache.allocator.check_invariants()
        for layer, block in tiering.cold:  # every block the tiering calls cold really is on the SSD only
            handle = cache.tiered_layers[layer].blocks[block]
            self.assertEqual([r.tier for r in cache.allocator.info(handle).current()], [Tier.SSD])
        self.assertGreater(tiering.counts["moves_started"], len(tiering.cold))
        check_master(self, cache, history)
        close(cache, directory)

    def test_failed_stage_raises_and_release_still_works(self):
        cache, tiering, directory = make("B1", faults=FaultPlan(eof_calls=frozenset(range(20, 400))))
        with self.assertRaises(TieredCacheError):
            drive(self, cache, SCHEDULE)
        close(cache, directory)

    def test_b0_and_reuse_are_refused(self):
        tiering = HotnessTiering()
        alloc = build_allocator(cpu_bytes=MIB, slot_bytes=64 * KIB, device="cpu", slab_bytes=64 * KIB)
        with self.assertRaises(ValueError):
            TieredCache(2, alloc, level="B0", tiering=tiering)
        TieredCache(2, alloc, level="B1", tiering=tiering)
        with self.assertRaises(ValueError):
            TieredCache(2, alloc, level="B1", tiering=tiering)
        self.assertIsNone(TieredCache(2, alloc, level="B1").tiering)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class HeatOfModeB(unittest.TestCase):
    def test_monitor_counts_every_update(self):
        """Without an SSD tier the tiering only monitors. Dense attention reads
        every block of every layer once per forward: equal frequencies."""
        cache, tiering, directory = make("B2", ssd=False)
        drive(self, cache, SCHEDULE)
        monitor = tiering.monitor
        self.assertEqual(monitor.step, len(SCHEDULE) - 1)
        profile = monitor.layer_profile()
        self.assertEqual(sorted(profile), ORDER)
        for layer in ORDER:
            prof = profile[layer]
            blocks = len(cache.tiered_layers[layer].blocks)
            self.assertEqual(prof.blocks, blocks)
            # every block is read in each forward from the one that created it on
            expected = sum(min(blocks, -(-(7 + step) // 4)) for step in range(len(SCHEDULE)))
            self.assertEqual(prof.reads, expected)
        rates = {round(profile[layer].mean_rate, 9) for layer in ORDER}
        self.assertEqual(len(rates), 1)
        report = tiering.layer_report(cache)
        self.assertEqual([row["updates"] for row in report], [len(SCHEDULE)] * 4)
        ranks = tiering.rank_layers(cache, link_bytes_per_s=1e9)
        self.assertEqual(sorted(r.layer for r in ranks), ORDER)
        self.assertIsNone(tiering.rebalance(cache))
        close(cache, directory)

    def test_debug_log_replays_and_cross_checks(self):
        with tempfile.TemporaryDirectory() as logs:
            path = Path(logs) / "events.jsonl"
            benchmark = Telemetry("benchmark")
            with Telemetry("debug", path=path) as debug:
                for telemetry in (debug, benchmark):
                    cache, tiering, directory = make("B2", telemetry=telemetry)
                    torch.manual_seed(0)
                    drive(self, cache, [(ORDER, 1)])
                    cache.release()
                    drive(self, cache, SCHEDULE)
                    if telemetry is debug:
                        monitor = tiering.monitor
                        half_life = monitor.half_life
                        snapshot = {stream: tuple(monitor.stream_heats(*stream)) for stream in monitor.streams()}
                        self.assertEqual(set(snapshot), {(layer, None) for layer in ORDER})
                        self.assertTrue(all(snapshot.values()))
                        debug.flush()
                        live_events = list(read_events(path))
                        records = cache.stats()
                    close(cache, directory)
                kept = debug.counters()
            events = list(read_events(path))
        replayed = HotnessMonitor.replay(live_events, half_life=half_life)
        self.assertEqual({stream: tuple(replayed.stream_heats(*stream)) for stream in replayed.streams()}, snapshot)
        self.assertEqual(HotnessMonitor.replay(events, half_life=half_life).streams(), [])
        # the counters the debug run kept in memory are exactly what its log gives;
        # a separate benchmark run counts the same events and bytes (waits are wall time)
        self.assertEqual(summarize(events), kept)
        for field in ("events", "nbytes", "tokens"):
            self.assertEqual(summarize(events)[field], benchmark.counters()[field])
        counts = summarize(events)["events"]
        self.assertEqual(counts["transfer:spill"], records.spills)
        self.assertEqual(counts["transfer:stage"], records.stages)
        self.assertEqual(counts[Kind.READ.value], len(ORDER) * (len(SCHEDULE) + 1))
        self.assertGreater(counts["decision:demote"], 0)
        self.assertTrue(any(e.kind is Kind.DECISION and "density" in (e.detail or {}).get("reason", "")
                            for e in events))


ENV_B = False
if HAS_HF:
    import transformers

    ENV_B = transformers.__version__ == "5.24.1"


@unittest.skipUnless(ENV_B, "needs environment B: torch and Transformers 5.24.1")
class GenerateWithColdBlocks(unittest.TestCase):
    def test_generation_matches_dynamic_cache(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

        torch.manual_seed(271828)
        config = Qwen3Config(vocab_size=97, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                             max_position_embeddings=256, attention_dropout=0.0, bos_token_id=1,
                             pad_token_id=0, eos_token_id=None, use_cache=True, use_sliding_window=False)
        config._attn_implementation = "eager"
        model = Qwen3ForCausalLM(config).eval()
        ids = torch.randint(3, 97, (1, 37), generator=torch.Generator().manual_seed(5))
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

        def generate(cache):
            with torch.inference_mode():
                return model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), cache=cache,
                                      cache_implementation=None, prefill_chunk_size=8, disable_compile=True,
                                      use_cache=True, do_sample=False, num_beams=1, max_new_tokens=24,
                                      return_dict_in_generate=True, output_logits=True, eos_token_id=None,
                                      pad_token_id=0)

        native = generate(DynamicCache(config=config))
        for level in ("B1", "B2", "B3"):
            with self.subTest(level=level):
                cache, tiering, directory = make(level, cpu_limit=6 * KIB)
                out = generate(cache)
                self.assertTrue(torch.equal(out.sequences, native.sequences))
                for mine, theirs in zip(out.logits, native.logits):
                    self.assertTrue(torch.equal(mine, theirs))
                self.assertGreater(cache.stats().spills, 0)
                self.assertGreater(len(tiering.cold), 0)
                for index, layer in enumerate(cache.tiered_layers):
                    keys, values = layer.master()
                    want = native.past_key_values.layers[index]
                    self.assertTrue(torch.equal(keys, want.keys))
                    self.assertTrue(torch.equal(values, want.values))
                close(cache, directory)


if __name__ == "__main__":
    unittest.main()
