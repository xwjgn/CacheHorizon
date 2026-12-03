"""``proj21_hf.planner``: schedule, simulation, adaptive decision, calibration (stdlib only)."""

import json
import math
import random
import subprocess
import sys
import tempfile
import tomllib
import unittest
from dataclasses import replace
from pathlib import Path

from proj21_hf.planner import (FRAGMENTATION, Calibration, Compute, Link, Memory, Workspace, calibrate, candidate_chunks, decide, evaluate,
                               expand_rows,
                               fit_compute, fit_workspace, forward_times, least_squares, link_from, locked_bytes,
                               schedule, simulate, spilled)
from proj21_hf.residency import Geometry, cache_bytes, gather_bytes, layout, spread, traffic_of

MIB, GIB = 1 << 20, 1 << 30
ROOT = Path(__file__).resolve().parents[2]
QWEN4B = Geometry(layers=36, bytes_per_token=4096, block_tokens=1024)  # 8 KV heads x 128 x bf16, per layer
FAST = Link(h2d_bytes_per_s=25e9, d2h_bytes_per_s=25e9)
ZERO = Compute(0.0, 0.0, 0.0)


class Schedule(unittest.TestCase):
    def test_versions(self):
        self.assertEqual(schedule(10, 3, 4), ([4, 4, 2, 1, 1], 3))
        self.assertEqual(schedule(10, 3, 4, last_token_apart=True), ([4, 4, 1, 1, 1, 1], 4))
        self.assertEqual(schedule(10, 1, None), ([10], 1))
        self.assertEqual(schedule(10, 1, None, last_token_apart=True), ([10], 1))
        self.assertEqual(schedule(1, 2, 4, last_token_apart=True), ([1, 1], 1))
        with self.assertRaises(ValueError):
            schedule(0, 1, 4)


class Simulation(unittest.TestCase):
    def test_bytes_are_the_exact_traffic(self):
        rng = random.Random(5)
        for _ in range(200):
            geometry = Geometry(rng.randint(1, 6), rng.choice([8, 64]), rng.choice([1, 4, 16]))
            prompt, new = rng.randint(1, 120), rng.randint(1, 6)
            chunk = rng.choice([None, rng.randint(1, 50)])
            lengths, prefill = schedule(prompt, new, chunk, last_token_apart=rng.random() < 0.5)
            resident = rng.sample(range(geometry.layers), rng.randint(0, geometry.layers))
            line = simulate(geometry, lengths, prefill, resident, Compute(1e-4, 1e-6, 1e-9), FAST)
            flow = traffic_of(geometry, lengths, prefill, len(resident))
            self.assertEqual((line.h2d_bytes, line.d2h_bytes), (flow.h2d, flow.d2h))
            self.assertEqual(len(line.token_seconds), new)
            self.assertEqual(list(line.token_seconds), sorted(line.token_seconds))

    def test_all_resident_is_compute_only(self):
        compute = Compute(1e-3, 2e-6, 1e-9, prefill_overhead=0.01, decode_overhead=0.002)
        lengths, prefill = schedule(4096, 5, 1024)
        line = simulate(QWEN4B, lengths, prefill, range(36), compute, FAST)
        expected, history, times = 0.0, 0, []
        for index, size in enumerate(lengths):
            expected += 36 * compute.layer(size, history + size)
            expected += compute.prefill_overhead if index < prefill else compute.decode_overhead
            history += size
            if index >= prefill - 1:
                times.append(expected)
        for got, want in zip(line.token_seconds, times):
            self.assertAlmostEqual(got, want, places=12)
        self.assertEqual((line.wait_prefill, line.wait_decode, line.h2d_bytes), (0.0, 0.0, 0))

    def test_without_compute_the_link_is_the_time(self):
        """Loads run back to back: the H2D stream never idles."""
        link = Link(10e9, 1e18)
        lengths, prefill = schedule(8192, 9, 2048)
        line = simulate(QWEN4B, lengths, prefill, (), ZERO, link)
        self.assertAlmostEqual(line.e2e, line.h2d_bytes / 10e9, places=9)
        self.assertAlmostEqual(line.wait_prefill + line.wait_decode, line.e2e, places=9)
        # with a per-transfer cost, every loaded block adds it once
        costly = simulate(QWEN4B, lengths, prefill, (), ZERO, Link(10e9, 1e18, 1e-4))
        loads = sum(QWEN4B.blocks(sum(lengths[:i])) for i in range(1, len(lengths))) * 36
        writes = sum((start + size - 1) // 1024 - start // 1024 + 1
                     for start, size in zip([sum(lengths[:i]) for i in range(len(lengths))], lengths)) * 36
        self.assertGreaterEqual(costly.e2e - line.e2e, loads * 1e-4 - 1e-9)  # a slot also waits for write-backs
        self.assertLessEqual(costly.e2e - line.e2e, (loads + writes) * 1e-4 + 1e-9)

    def test_host_submission_delays_the_compute(self):
        """With an instant link and no compute, the host's submission of
        every copy is the time: write-backs and the prefetch of the next
        layer are submitted before the layer's compute is launched."""
        lengths, prefill = schedule(8192, 9, 2048)
        line = simulate(QWEN4B, lengths, prefill, (), ZERO, Link(1e18, 1e18, submit_seconds=1e-4))
        loads = sum(QWEN4B.blocks(sum(lengths[:i])) for i in range(1, len(lengths))) * 36
        writes = sum((start + size - 1) // 1024 - start // 1024 + 1
                     for start, size in zip([sum(lengths[:i]) for i in range(len(lengths))], lengths)) * 36
        self.assertAlmostEqual(line.e2e, (loads + writes) * 1e-4, delta=1e-6)
        held = simulate(QWEN4B, lengths, prefill, range(36), ZERO, Link(1e18, 1e18, submit_seconds=1e-4))
        self.assertEqual(held.e2e, 0.0)  # nothing to copy

    def test_a_half_duplex_link_is_one_channel(self):
        """Without compute, loads and write-backs take turns on the channel:
        the time is all bytes over the bandwidth, except the write-back of
        the last update, which runs after the last token."""
        lengths, prefill = schedule(8192, 9, 2048)
        full = simulate(QWEN4B, lengths, prefill, (), ZERO, Link(10e9, 10e9))
        half = simulate(QWEN4B, lengths, prefill, (), ZERO, Link(10e9, 10e9, duplex=False))
        self.assertEqual((half.h2d_bytes, half.d2h_bytes), (full.h2d_bytes, full.d2h_bytes))
        total = (half.h2d_bytes + half.d2h_bytes) / 10e9
        self.assertLessEqual(half.e2e, total + 1e-9)
        self.assertGreaterEqual(half.e2e, total - lengths[-1] * QWEN4B.bytes_per_token / 10e9 - 1e-9)
        self.assertGreater(half.e2e, full.e2e)

    def test_compute_hides_the_loads(self):
        """Loads shorter than a layer's compute wait only for the first one of the run."""
        lengths, prefill = schedule(4096, 4, 1024)
        slow = Compute(5e-3, 0.0, 0.0)  # 5 ms per layer, far above any 4 MiB-per-1K-token load at 25 GB/s
        line = simulate(QWEN4B, lengths, prefill, (), slow, FAST)
        resident = simulate(QWEN4B, lengths, prefill, range(36), slow, FAST)
        self.assertAlmostEqual(line.e2e, resident.e2e, delta=1e-3)
        self.assertLess(line.wait_prefill + line.wait_decode, 1e-3)

    def test_more_resident_layers_never_slow_it_down(self):
        rng = random.Random(9)
        for _ in range(100):
            geometry = Geometry(rng.randint(2, 12), 4096, rng.choice([16, 256]))
            prompt, new = rng.randint(64, 3000), rng.randint(1, 8)
            lengths, prefill = schedule(prompt, new, rng.choice([None, 128, 512]))
            compute = Compute(rng.uniform(0, 1e-3), rng.uniform(0, 1e-6), rng.uniform(0, 1e-9),
                              rng.uniform(0, 1e-2), rng.uniform(0, 1e-3))
            link = Link(rng.uniform(5e9, 30e9), rng.uniform(5e9, 30e9), rng.choice([0.0, 2e-5]),
                        duplex=rng.random() < 0.5, submit_seconds=rng.choice([0.0, 5e-5]))
            times = [simulate(geometry, lengths, prefill, spread(geometry.layers, r), compute, link).e2e
                     for r in range(geometry.layers + 1)]
            for fewer, more in zip(times, times[1:]):
                self.assertLessEqual(more, fewer + 1e-12)


def models():
    """Workspace growing with C x S (mask, attention), compute of a ~4B model on a mid GPU."""
    workspace = Workspace(a0=300 * MIB, a1=60 * 1024, a2=4 * 4096, a3=2.0)
    compute = Compute(b0=2e-4, b1=6e-7, b2=1.5e-11, prefill_overhead=0.02, decode_overhead=0.004, b3=9e-9)
    return workspace, compute, Link(24e9, 22e9, 1e-5)


class Decision(unittest.TestCase):
    def setUp(self):
        self.workspace, self.compute, self.link = models()

    def decide(self, prompt, budget, geometry=QWEN4B, new=32, **options):
        memory = Memory(budget, weights_bytes=int(7.6 * GIB), slack_bytes=128 * MIB)
        return decide(geometry, prompt, new, memory, self.workspace, self.compute, self.link, **options)

    def test_each_candidate_fills_its_room(self):
        best, candidates = self.decide(65536, 14 * GIB)
        self.assertIn(best, candidates)
        self.assertEqual(best.timeline.e2e, min(c.timeline.e2e for c in candidates))
        for choice in candidates:
            self.assertLessEqual(choice.gpu_bytes, 14 * GIB)
            count = len(choice.resident)
            self.assertEqual(choice.resident, spread(36, count))
            if count < 36:  # one more resident layer would not fit
                more = layout(QWEN4B, 65536, 32, choice.chunk or 65536, spread(36, count + 1))
                self.assertGreater(choice.gpu_bytes - choice.plan.gpu_bytes + more.gpu_bytes, 14 * GIB)

    def test_it_adapts_to_memory_length_and_heads(self):
        small, _ = self.decide(65536, 12 * GIB)
        large, _ = self.decide(65536, 15 * GIB)
        self.assertGreaterEqual(len(large.resident), len(small.resident))
        self.assertLessEqual(large.timeline.e2e, small.timeline.e2e)
        short, _ = self.decide(32768, 13 * GIB)
        long, _ = self.decide(131072, 13 * GIB)
        self.assertGreater(len(short.resident), len(long.resident))
        wide = Geometry(36, 2 * 4096, 1024)  # twice the KV heads
        narrow_choice, _ = self.decide(65536, 13 * GIB)
        wide_choice, _ = self.decide(65536, 13 * GIB, geometry=wide)
        self.assertLess(len(wide_choice.resident), len(narrow_choice.resident))

    def test_the_trade_off_is_real(self):
        """The fastest candidate is neither the largest chunk (fewest re-reads) nor
        the one with the most resident layers, for this model and budget."""
        best, candidates = self.decide(65536, 12 * GIB, new=256)
        self.assertEqual((best.chunk, len(best.resident)), (2048, 6))
        largest = max(candidates, key=lambda c: c.chunk or 65536)
        most = max(candidates, key=lambda c: len(c.resident))
        self.assertLess(best.timeline.e2e, largest.timeline.e2e)
        self.assertLess(best.timeline.e2e, most.timeline.e2e)

    def test_objectives_and_limits(self):
        e2e, candidates = self.decide(65536, 13 * GIB)
        ttft, _ = self.decide(65536, 13 * GIB, objective="ttft")
        self.assertEqual(ttft.timeline.ttft, min(c.timeline.ttft for c in candidates))
        limit = sorted(c.timeline.tpot for c in candidates)[len(candidates) // 2]
        limited, kept = self.decide(65536, 13 * GIB, objective="ttft", tpot_limit=limit)
        self.assertTrue(all(c.timeline.tpot <= limit for c in kept))
        self.assertLessEqual(limited.timeline.tpot, limit)
        with self.assertRaises(ValueError):
            self.decide(65536, 13 * GIB, tpot_limit=1e-9)
        with self.assertRaises(ValueError):
            self.decide(65536, 13 * GIB, objective="bytes")

    def test_nothing_fits(self):
        with self.assertRaises(ValueError):
            self.decide(262112, 9 * GIB)

    def test_evaluate_matches_decide(self):
        best, _ = self.decide(65536, 13 * GIB)
        memory = Memory(13 * GIB, int(7.6 * GIB), 128 * MIB)
        again = evaluate(QWEN4B, 65536, 32, best.chunk, best.resident, memory, self.workspace, self.compute,
                         self.link)
        self.assertEqual(again, best)

    def test_candidate_chunks(self):
        self.assertEqual(candidate_chunks(3000), [512, 1024, 2048, None])  # 512: the smallest calibrated
        self.assertEqual(candidate_chunks(3000, 256), [256, 512, 1024, 2048, None])
        self.assertEqual(candidate_chunks(512), [None])


class Fitting(unittest.TestCase):
    def test_least_squares_recovers_coefficients(self):
        rows = [[1.0, x, x * x] for x in range(-5, 6)]
        coef = least_squares(rows, [3 - 2 * x + 0.5 * x * x for x in range(-5, 6)])
        for got, want in zip(coef, [3, -2, 0.5]):
            self.assertAlmostEqual(got, want, places=9)
        with self.assertRaises(ValueError):
            least_squares([[1.0, 2.0], [2.0, 4.0]], [1.0, 2.0])

    def test_workspace_and_compute_fits(self):
        truth_space, truth_compute, _ = models()
        grid = [(c, s) for c in (512, 1024, 2048, 4096, 8192) for s in (4096, 8192, 16384) if c <= s]
        space = fit_workspace([(c, s, truth_space.bytes(c, s)) for c, s in grid], minimum_margin=0)
        for c, s in [(16384, 131072), (512, 262144)]:  # far outside the calibration grid
            self.assertAlmostEqual(space.bytes(c, s) / truth_space.bytes(c, s), 1.0, places=6)
        noisy = fit_workspace([(c, s, truth_space.bytes(c, s) + (MIB if c == 512 else 0)) for c, s in grid],
                              minimum_margin=0)
        self.assertTrue(all(noisy.bytes(c, s) >= truth_space.bytes(c, s) for c, s in grid))
        compute = fit_compute([(c, s, truth_compute.layer(c, s)) for c, s in grid + [(1, 4097), (1, 16385)]])
        for c, s in [(1, 131072), (8192, 131072)]:
            self.assertAlmostEqual(compute.layer(c, s) / truth_compute.layer(c, s), 1.0, places=6)


class Fragmentation(unittest.TestCase):
    def test_room_for_the_largest_mask(self):
        space = Workspace(0.0, 0.0, 0.0, 0.0, margin=256 * MIB, mask_bytes=2, fragmentation=1.25)
        self.assertEqual(space.largest_mask([16384, 1, 1]), 16386 * 2)  # one chunk runs without a mask
        self.assertEqual(space.largest_mask([8192, 8192, 1]), 256 * MIB)  # 8192 x 16384 x bf16
        self.assertEqual(space.largest_mask([4096] * 8 + [1]), 4096 * 32768 * 2)
        self.assertEqual(space.fragmentation_bytes([8192, 8192, 1]), 64 * MIB)  # 1.25 masks, less the margin
        self.assertEqual(space.fragmentation_bytes([2048] * 8 + [1]), 0)  # 160 MiB: the margin covers it
        self.assertEqual(space.peak([8192, 8192, 1]), 256 * MIB + 64 * MIB)
        self.assertEqual(replace(space, mask_bytes=0).peak([8192, 8192, 1]), 256 * MIB)

    def test_the_r4_false_fit_is_refused(self):
        """r4: 16K, C = 8192 with 14 resident layers ran out of memory; 12
        ran. The fitted r4 models with the allowance tell them apart, and the
        adaptive choices of the r4 evaluation stay the same."""
        fit = Calibration.from_dict(json.loads((ROOT / "results/r4/b3_fit.json").read_text()))
        memory = fit.memory(10 * GIB)

        def fits(count, chunk=8192, prompt=16384):
            choice = evaluate(fit.geometry, prompt, 32, chunk, spread(36, count), memory, fit.workspace,
                              fit.compute, fit.link, last_token_apart=fit.last_token_apart)
            return choice.gpu_bytes <= memory.budget_bytes

        self.assertFalse(fits(14))
        self.assertTrue(fits(12))
        self.assertTrue(fits(4, chunk=4096, prompt=32768))  # ran with the same 256 MiB mask
        for prompt, chunk, count in [(8192, None, 36), (16384, 2048, 23), (32768, 2048, 7)]:
            best, _ = decide(fit.geometry, prompt, 32, memory, fit.workspace, fit.compute, fit.link,
                             last_token_apart=fit.last_token_apart)
            self.assertEqual((best.chunk, len(best.resident)), (chunk, count))


def fake_rows(geometry, workspace, compute, link, weights):
    """Results as scripts/b3_bench.py writes them, generated by the models themselves."""
    rows = []
    for method in ("B3", "B2"):
        for prompt in (4096, 8192, 16384):
            for chunk in (512, 2048, 8192):
                lengths, prefill = schedule(prompt, 8, chunk, last_token_apart=True)
                resident = tuple(range(geometry.layers)) if method == "B3" else ()
                plan = layout(geometry, prompt, 8, chunk, resident)
                line = simulate(geometry, lengths, prefill, resident, compute, link)
                calls, history = [], 0
                for size in lengths:
                    calls += [dict(layer=i, chunk=size, history=history, seconds=compute.layer(size, history + size))
                              for i in range(geometry.layers)]
                    history += size
                peak = weights + workspace.peak(lengths) + plan.buffer_bytes + plan.gather_bytes
                run = dict(ttft_seconds=line.ttft, e2e_seconds=line.e2e, decode_seconds=line.e2e - line.ttft,
                           tpot_seconds=line.tpot,
                           base_allocated_bytes=weights, peak_allocated_bytes=peak, peak_reserved_bytes=peak + MIB,
                           layer_calls=calls,
                           layout=dict(resident=list(resident), bytes_per_token=geometry.bytes_per_token,
                                       streaming_layers=geometry.layers - len(resident), forwards=lengths,
                                       prefill_forwards=prefill, buffer_bytes=plan.buffer_bytes,
                                       gather_bytes=plan.gather_bytes))
                rows.append(dict(outcome="ok", runs=[run], point=dict(
                    method=method, prompt=prompt, new=8, chunk=chunk, block_tokens=geometry.block_tokens)))
    rows.append(dict(outcome="oom", runs=[], point=dict(method="B3", prompt=1, new=1, chunk=1, block_tokens=1)))
    return rows


class Links(unittest.TestCase):
    def test_duplex_is_read_from_the_concurrent_measurement(self):
        def rows(both):
            return [dict(bytes=n, h2d_bytes_per_s=14.3e9, d2h_bytes_per_s=14.2e9, duplex_bytes_per_s=both)
                    for n in (1 << 20, 1 << 22, 1 << 24)]
        self.assertEqual(link_from(rows(14.3e9), 1 << 22), Link(14.3e9, 14.2e9, duplex=False))  # the 5060 Ti
        self.assertTrue(link_from(rows(27e9), 1 << 22).duplex)
        self.assertTrue(link_from([{k: v for k, v in r.items() if k != "duplex_bytes_per_s"}
                                   for r in rows(0)], 1 << 22).duplex)  # not measured: as before
        self.assertTrue(link_from(rows(14.3e9), 1 << 22, duplex=True).duplex)


class Calibrating(unittest.TestCase):
    def test_recovers_the_models_it_was_given(self):
        geometry = Geometry(6, 4096, 256)
        workspace, compute, link = models()
        rows = fake_rows(geometry, workspace, compute, link, weights=3 * GIB)
        calibration = calibrate(rows, Link(link.h2d_bytes_per_s, link.d2h_bytes_per_s))
        self.assertEqual(calibration.geometry, geometry)
        self.assertLess(max(calibration.sources["streaming_errors"].values()), 1e-9)
        self.assertTrue(calibration.last_token_apart)
        self.assertEqual((calibration.weights_bytes, calibration.slack_bytes), (3 * GIB, 0))
        self.assertEqual(calibration.sources["cached_bytes_max"], MIB)  # recorded, not charged
        self.assertEqual((calibration.workspace.mask_bytes, calibration.workspace.fragmentation), (2, FRAGMENTATION))
        old = calibration.to_dict()
        for name in ("mask_bytes", "fragmentation"):  # a fit made before the allowance charges none
            del old["workspace"][name]
        self.assertEqual(Calibration.from_dict(old).workspace.fragmentation_bytes([8192, 8192, 1]), 0)
        self.assertEqual(calibration.link.seconds_per_transfer, link.seconds_per_transfer)
        for c, s in [(1024, 65536), (8192, 131072)]:
            self.assertTrue(math.isclose(calibration.workspace.bytes(c, s) - calibration.workspace.margin,
                                         workspace.bytes(c, s), rel_tol=1e-6))
            self.assertTrue(math.isclose(calibration.compute.layer(c, s), compute.layer(c, s), rel_tol=1e-6))
        self.assertAlmostEqual(calibration.compute.prefill_overhead, compute.prefill_overhead, places=9)
        self.assertAlmostEqual(calibration.compute.decode_overhead, compute.decode_overhead, places=9)
        self.assertLess(calibration.sources["compute_errors"]["mean_abs"], 1e-6)
        self.assertLess(abs(calibration.sources["workspace_errors"]["worst"]), 1e-6)
        memory = calibration.memory(12 * GIB)
        self.assertEqual(memory.budget_bytes - memory.weights_bytes, 9 * GIB)
        with self.assertRaises(ValueError):
            calibrate([r for r in rows if r["point"]["method"] == "B2"], link)

    def test_device_specific_calibration_and_fragmentation(self):
        workspace, compute, link = models()
        rows = fake_rows(Geometry(6, 4096, 256), workspace, compute, link, weights=3 * GIB)
        for row in rows:
            row["env"] = {"gpu": "NVIDIA GeForce RTX 3090"}
        fit = calibrate(rows, link)
        self.assertEqual(fit.workspace.fragmentation, 0)
        self.assertEqual(fit.sources["fragmentation_source"], "no_device_measurement")
        self.assertEqual(calibrate(rows, link, fragmentation=0.75).workspace.fragmentation, 0.75)
        with self.assertRaises(ValueError):
            calibrate(rows, link, fragmentation=float("nan"))
        rows[0]["env"]["gpu"] = "NVIDIA GeForce RTX 5060 Ti"
        with self.assertRaisesRegex(ValueError, "different"):
            calibrate(rows, link)

    def test_host_submission_cost(self):
        """A host cost per copy shows in TPOT (each decode step re-submits every
        streamed block); the fit finds it with the channel cost."""
        geometry = Geometry(6, 4096, 256)
        workspace, compute, link = models()
        link = replace(link, seconds_per_transfer=0.0, submit_seconds=1.5e-4)
        rows = fake_rows(geometry, workspace, compute, link, weights=3 * GIB)
        calibration = calibrate(rows, Link(link.h2d_bytes_per_s, link.d2h_bytes_per_s))
        self.assertEqual((calibration.link.seconds_per_transfer, calibration.link.submit_seconds), (0.0, 1.5e-4))
        self.assertLess(max(calibration.sources["streaming_errors"].values()), 1e-9)

    def test_compact_relay_rows(self):
        """Rows relayed from the device in compact form (forwards run-length
        encoded, repeats without a layout) fit the same models."""
        geometry = Geometry(6, 4096, 256)
        workspace, compute, link = models()
        rows = fake_rows(geometry, workspace, compute, link, weights=3 * GIB)
        reference = calibrate(rows, link)
        compact = json.loads(json.dumps(rows))
        for row in compact:
            for run in row["runs"]:
                forwards, rle = run["layout"].pop("forwards"), []
                for size in forwards:
                    if rle and rle[-1][0] == size:
                        rle[-1][1] += 1
                    else:
                        rle.append([size, 1])
                run["layout"]["forwards_rle"] = rle
            if row["runs"]:
                row["runs"].append({k: v for k, v in row["runs"][0].items() if k != "layout"})
        expanded = expand_rows(compact)
        self.assertEqual(expanded[0]["runs"][0]["layout"]["forwards"], rows[0]["runs"][0]["layout"]["forwards"])
        self.assertEqual(expanded[0]["runs"][1]["layout"], expanded[0]["runs"][0]["layout"])
        self.assertNotIn("forwards", compact[0]["runs"][0]["layout"])  # the input is left as it was
        again = calibrate(compact, link)
        self.assertEqual((again.compute, again.workspace, again.link), (reference.compute, reference.workspace,
                                                                         reference.link))

    def test_per_forward_sums_and_spilled_runs(self):
        """Rows sent back with ``layer_forwards`` instead of every call fit the
        same models; a run that spilled into shared memory is left out."""
        geometry = Geometry(6, 4096, 256)
        workspace, compute, link = models()
        rows = fake_rows(geometry, workspace, compute, link, weights=3 * GIB)
        bare = Link(link.h2d_bytes_per_s, link.d2h_bytes_per_s)
        reference = calibrate(rows, bare)
        for row in rows:
            for run in row["runs"]:
                calls = run.pop("layer_calls")
                run["layer_forwards"] = [dict(chunk=c, history=h, layers=n, seconds=t)
                                         for c, h, n, t in forward_times(dict(layer_calls=calls))]
        self.assertEqual(calibrate(rows, bare), reference)
        spilled = json.loads(json.dumps(rows[0]))
        spilled["shared_usage_bytes_peak"] = GIB
        spilled["runs"][0]["peak_allocated_bytes"] *= 3  # slowed and inflated by the spill
        spilled["runs"][0]["layer_forwards"] = [dict(f, seconds=f["seconds"] * 10)
                                               for f in spilled["runs"][0]["layer_forwards"]]
        self.assertEqual(calibrate(rows + [spilled], bare), reference)

    def test_page_locked_memory_is_not_a_spill(self):
        """WDDM counts page-locked host memory as shared: only the excess is a spill."""
        run = dict(host_locked_bytes=4 * GIB)
        self.assertFalse(spilled(dict(shared_usage_bytes_peak=4 * GIB + 100 * MIB, runs=[run])))
        self.assertTrue(spilled(dict(shared_usage_bytes_peak=4 * GIB + 300 * MIB, runs=[run])))
        self.assertTrue(spilled(dict(shared_usage_bytes_peak=300 * MIB, runs=[{}])))  # native: nothing locked
        self.assertFalse(spilled(dict(runs=[run])))  # not sampled (Linux)
        # older results: the pool from the layout, rounded up as pin_memory does
        # (36 layers x 16 blocks of 4 MiB in 4 MiB classes = 2304 MiB, plus a 64 MiB slab)
        old = dict(layout=dict(slot_bytes=16 * 4 * MIB, bytes_per_token=4096, block_bytes=4 * MIB,
                               streaming_layers=36))
        self.assertEqual(locked_bytes(old), 4 * GIB)

    def test_half_duplex_calibration(self):
        geometry = Geometry(6, 4096, 256)
        workspace, compute, link = models()
        link = replace(link, duplex=False)
        rows = fake_rows(geometry, workspace, compute, link, weights=3 * GIB)
        calibration = calibrate(rows, Link(link.h2d_bytes_per_s, link.d2h_bytes_per_s, duplex=False))
        self.assertEqual(calibration.link, link)

    def test_gather_and_slots_are_counted_once(self):
        workspace, compute, link = models()
        memory = Memory(10 * GIB, 4 * GIB, 0)
        best, _ = decide(QWEN4B, 16384, 32, memory, workspace, compute, link, chunk_sizes=[2048])
        slot, region = cache_bytes(QWEN4B, 16384, 32, len(best.resident))
        self.assertEqual(best.gpu_bytes, 4 * GIB + best.workspace_bytes + 2 * slot + region
                         + gather_bytes(QWEN4B, 16384, 32))


class Script(unittest.TestCase):
    """``scripts/b3_bench.py`` fit, plan and check need no torch."""

    ROOT = Path(__file__).resolve().parents[2]

    def run_script(self, *args):
        done = subprocess.run([sys.executable, str(self.ROOT / "scripts" / "b3_bench.py"), *args],
                              capture_output=True, text=True, timeout=300)
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        return done.stdout

    def test_plan_emits_the_choice_printed_for_each_objective(self):
        from scripts.b3_bench import expand

        # For this measured fit, optimizing the first token and the whole request picks different plans.
        fit = self.ROOT / "results/r4/b3_fit.json"
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "plan.toml"
            config = Path(folder) / "source.toml"
            config.write_text("[defaults]\nchunk = 777\n", encoding="utf-8")
            for options, chunk, layers in [((), 2048, 23), (("--objective", "ttft"), None, 3)]:
                with self.subTest(options=options):
                    output = self.run_script("plan", "--fit", str(fit), "--budget-gib", "10",
                                             "--prompt", "16384", *options, "--config", str(config), "--emit", str(target))
                    emitted = tomllib.loads(target.read_text(encoding="utf-8"))
                    points = expand(emitted["phases"]["evaluation"], emitted["defaults"])
                    [adaptive] = [p for p in points if "adaptive" in p["label"].split("+")]
                    resident = list(spread(36, layers))
                    self.assertIn(f"choose C={chunk} r={layers} {resident}", output)
                    self.assertEqual(adaptive.get("chunk"), chunk)
                    self.assertEqual(adaptive["resident"], ",".join(map(str, resident)))

    def test_fit_plan_check(self):
        geometry = Geometry(6, 4096, 256)
        workspace, compute, link = models()
        rows = fake_rows(geometry, workspace, compute, link, weights=3 * GIB)
        for row in rows:
            for run in row["runs"]:
                run["layout"]["block_bytes"] = geometry.block_bytes
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "cal.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            sizes = [1 << 16, 1 << 20, 1 << 22, 1 << 24]
            (folder / "link.json").write_text(json.dumps(dict(link=[
                dict(bytes=n, h2d_bytes_per_s=link.h2d_bytes_per_s, d2h_bytes_per_s=link.d2h_bytes_per_s,
                     duplex_bytes_per_s=link.h2d_bytes_per_s + link.d2h_bytes_per_s) for n in sizes])),
                encoding="utf-8")
            self.run_script("fit", "--results", str(folder / "cal.jsonl"), "--link", str(folder / "link.json"),
                            "--output", str(folder / "fit.json"))
            fitted = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
            self.assertEqual(fitted["link"]["seconds_per_transfer"], link.seconds_per_transfer)
            out = self.run_script("plan", "--fit", str(folder / "fit.json"), "--budget-gib", "6", "2",
                                  "--prompt", "32768", "--emit", str(folder / "eval.toml"))
            self.assertIn("choose C=", out)
            self.assertIn("M=2.0 GiB: no chunk size", out)
            phase = tomllib.loads((folder / "eval.toml").read_text(encoding="utf-8"))["phases"]["evaluation"]
            emitted = tomllib.loads((folder / "eval.toml").read_text(encoding="utf-8"))["defaults"]
            self.assertEqual(emitted["sdpa_backend"], "efficient")  # the calibration's kernel, not "auto"
            labels = [p["label"] for p in phase["points"]]
            [adaptive] = [p for p in phase["points"] if "adaptive" in p["label"]]
            count = len(adaptive["resident"].split(",")) if adaptive["resident"] else 0
            self.assertEqual(sum("placement" in label for label in labels), 2 if 0 < count < 6 else 0)
            counts = {len(p["resident"].split(",")) if p["resident"] else 0
                      for p in phase["points"] if p["method"] == "B3" and p["chunk"] == adaptive.get("chunk")}
            self.assertLessEqual({0, count}, counts)  # the grid at the adaptive chunk spans 0 to r_max
            self.assertEqual(sum("adaptive" in label for label in labels), 1)
            self.assertEqual(sum("bytes" in label for label in labels), 1)
            self.assertTrue({"native", "offloaded"} <= set(labels))
            out = self.run_script("check", "--fit", str(folder / "fit.json"), "--results", str(folder / "cal.jsonl"))
            e2e = [line for line in out.splitlines() if line.startswith("e2e:")]
            self.assertEqual(len(e2e), 1)
            self.assertIn("mean |error| 0.0%", e2e[0])  # the fake runs come from the same models


if __name__ == "__main__":
    unittest.main()
