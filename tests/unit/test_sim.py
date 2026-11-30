import unittest

from proj21_core.scheduling import (
    DeadlineScheduler, DemandFirstScheduler, EDFScheduler, FixedWindowScheduler, Link, RecoveryScheduler,
)
from proj21_core.sim import (
    HardwareProfile, SimRequest, SloSpec, percentile, simulate, summarize, weighted_percentile,
)

MB = 1_000_000
# Round numbers: one block = 16 tokens x 62500 B = 1 MB; SSD 100 MB/s, H2D 1000 MB/s,
# no per-operation latency, prefill 1000 tokens/s, 10 ms per iteration, no context cost.
HW = HardwareProfile(
    kv_bytes_per_token=62500, block_tokens=16, ssd_read_bytes_per_s=100 * MB,
    ssd_write_bytes_per_s=100 * MB, ssd_op_latency_s=1e-9, h2d_bytes_per_s=1000 * MB,
    h2d_op_latency_s=1e-9, chunk_blocks=4, staging_bytes=64 * MB, prefetch_staging_fraction=0.5,
    writeback_buffer_bytes=1 << 40, prefill_tokens_per_s=1000.0, step_base_s=0.01,
    decode_ctx_s_per_token=1e-12, max_batched_tokens=100_000, max_running=8, kv_capacity_tokens=1000)
SLO = SloSpec()


def req(rid, arrival, input_tokens=160, output=3, segments=(), writes=0):
    return SimRequest(rid, arrival, input_tokens, output, tuple(segments), writes)


class SingleRequest(unittest.TestCase):
    def test_no_reuse_timeline(self):
        res = simulate([req(0, 0.0, input_tokens=100, output=3)], DemandFirstScheduler(), HW, SLO)
        r, = res.records
        self.assertEqual((r.dispatch, r.ready), (0.0, 0.0))
        self.assertAlmostEqual(r.first_token, 0.01 + 0.1)        # one prefill iteration
        self.assertAlmostEqual(r.finish, 0.11 + 2 * 0.01, places=6)
        self.assertAlmostEqual(r.tpot_mean, 0.01, places=6)
        self.assertFalse(r.needs_recovery)

    def test_cpu_and_ssd_recovery_times(self):
        # 2 CPU blocks then 4 SSD blocks: SSD 4 MB at 100 MB/s, H2D 6 MB at 1 GB/s.
        res = simulate([req(0, 0.0, segments=[(1, 2), (2, 4)])], DemandFirstScheduler(), HW, SLO)
        r, = res.records
        self.assertEqual((r.cpu_bytes, r.ssd_bytes), (2 * MB, 4 * MB))
        self.assertAlmostEqual(r.ready, 0.04 + 0.004, places=6)
        self.assertAlmostEqual(r.recovery_floor, r.recovery_wait, places=6)  # alone: at the floor
        # 160 tokens, 96 reused: 64 prefilled.
        self.assertAlmostEqual(r.first_token, r.ready + 0.01 + 0.064, places=6)
        c = res.counters
        self.assertEqual((c["ssd_read_bytes"], c["h2d_bytes"], c["ssd_prefetch_read_bytes"]),
                         (4 * MB, 6 * MB, 0))

    def test_gpu_hits_are_ready_at_dispatch(self):
        res = simulate([req(0, 1.0, segments=[(0, 5)])], DemandFirstScheduler(), HW, SLO)
        self.assertEqual(res.records[0].ready, 1.0)
        self.assertFalse(res.records[0].needs_recovery)

    def test_full_hit_still_computes_one_token(self):
        res = simulate([req(0, 0.0, input_tokens=32, segments=[(0, 2)])], DemandFirstScheduler(), HW, SLO)
        self.assertAlmostEqual(res.records[0].first_token, 0.01 + 0.001)


def blocked_pair(window_scheduler):
    """Request 0 fills the KV space for 1 s; request 1 waits with 8 SSD blocks."""
    first = req(0, 0.0, input_tokens=900, output=1)
    second = req(1, 0.01, input_tokens=160, output=1, segments=[(2, 8)])
    return simulate([first, second], window_scheduler, HW, SLO)


class Prefetch(unittest.TestCase):
    def test_queued_ssd_reads_hide_behind_the_queue(self):
        on_demand = blocked_pair(DemandFirstScheduler()).records[1]
        window = blocked_pair(FixedWindowScheduler(window=1)).records[1]
        self.assertGreater(on_demand.dispatch, 0.5)
        # Two 4 MB chunks: SSD 0.04 s each, H2D of chunk 1 overlaps the second read.
        self.assertAlmostEqual(on_demand.recovery_wait, 0.08 + 0.004, places=5)
        self.assertAlmostEqual(window.dispatch, on_demand.dispatch)
        self.assertAlmostEqual(window.recovery_wait, 0.008, places=5)  # only H2D of 8 MB left
        self.assertEqual(window.prefetched_bytes, 8 * MB)
        self.assertEqual(blocked_pair(FixedWindowScheduler(window=0)).records[1].prefetched_bytes, 0)

    def test_staging_limits_hold(self):
        many = [req(0, 0.0, input_tokens=900, output=50)]
        many += [req(i, 0.001 * i, input_tokens=160, output=1, segments=[(2, 10)]) for i in range(1, 30)]
        for scheduler in (EDFScheduler(), DeadlineScheduler(), FixedWindowScheduler(window=64)):
            res = simulate(many, scheduler, HW, SLO)
            self.assertLessEqual(res.counters["staging_peak_bytes"], HW.staging_bytes)
            self.assertEqual(res.counters["ssd_read_bytes"], 29 * 10 * MB)
            self.assertEqual(res.counters["h2d_bytes"], 29 * 10 * MB)
            self.assertTrue(all(r.finish > 0 for r in res.records))
            # Before request 0 finishes, at most the prefetch share may be staged.
            self.assertLessEqual(sum(r.prefetched_bytes for r in res.records),
                                 29 * 10 * MB)


class Accounting(unittest.TestCase):
    def workload(self):
        out = []
        for i in range(60):
            segments = [(0, 1), (1, i % 3 + 1), (2, i % 5)] if i % 5 else [(1, 2)]
            out.append(req(i, 0.05 * i, input_tokens=160 + 16 * (i % 7), output=1 + i % 9,
                           segments=[s for s in segments if s[1] > 0], writes=i % 4))
        return out

    def test_bytes_and_completion_are_conserved(self):
        work = self.workload()
        for scheduler in (DemandFirstScheduler(), FixedWindowScheduler(), EDFScheduler(), DeadlineScheduler()):
            res = simulate(work, scheduler, HW, SLO)
            ssd = sum(b for r in work for t, b in r.segments if t == 2) * HW.block_bytes
            cpu = sum(b for r in work for t, b in r.segments if t == 1) * HW.block_bytes
            c = res.counters
            self.assertEqual(c["ssd_read_bytes"], ssd)
            self.assertEqual(c["h2d_bytes"], ssd + cpu)
            self.assertEqual(c["ssd_write_bytes"], sum(r.ssd_write_blocks for r in work) * HW.block_bytes)
            for r in res.records:
                self.assertTrue(r.arrival <= r.dispatch <= r.ready <= r.first_token <= r.finish)

    def test_deterministic(self):
        work = self.workload()
        a = summarize(simulate(work, DeadlineScheduler(), HW, SLO), SLO, 0, 10)
        b = summarize(simulate(work, DeadlineScheduler(), HW, SLO), SLO, 0, 10)
        a["counters"].pop("scheduler_seconds")
        b["counters"].pop("scheduler_seconds")
        a.pop("scheduler_us_per_call")
        b.pop("scheduler_us_per_call")
        self.assertEqual(a, b)

    def test_a_scheduler_that_never_loads_is_reported(self):
        class Idle(RecoveryScheduler):
            name = "idle"

            def pick(self, link, candidates, now):
                return None

        with self.assertRaises(RuntimeError):
            simulate([req(0, 0.0, segments=[(1, 1)])], Idle(), HW, SLO)

    def test_a_scheduler_must_pick_a_candidate(self):
        class Wrong(RecoveryScheduler):
            name = "wrong"

            def pick(self, link, candidates, now):
                import copy
                return copy.copy(candidates[0])

        with self.assertRaises(RuntimeError):
            simulate([req(0, 0.0, segments=[(1, 1)])], Wrong(), HW, SLO)

    def test_kv_capacity_gates_dispatch(self):
        res = simulate([req(0, 0.0, input_tokens=900, output=1), req(1, 0.0, input_tokens=200, output=1)],
                       DemandFirstScheduler(), HW, SLO)
        self.assertGreaterEqual(res.records[1].dispatch, res.records[0].finish)

    def test_oversized_request_still_runs_alone(self):
        res = simulate([req(0, 0.0, input_tokens=5000, output=1)], DemandFirstScheduler(), HW, SLO)
        self.assertGreater(res.records[0].finish, 0)


class Metrics(unittest.TestCase):
    def test_percentiles(self):
        self.assertEqual(percentile([3, 1, 2, 4], 50), 2)
        self.assertEqual(percentile([3, 1, 2, 4], 99), 4)
        self.assertIsNone(percentile([], 50))
        self.assertEqual(weighted_percentile([(1.0, 98), (5.0, 2)], 95), 1.0)
        self.assertEqual(weighted_percentile([(1.0, 98), (5.0, 2)], 99), 5.0)

    def test_summary_window_and_slo(self):
        work = [req(0, 0.0, output=1), req(1, 5.0, output=1)]
        res = simulate(work, DemandFirstScheduler(), HW, SLO)
        m = summarize(res, SLO, 0.0, 1.0, HW.kv_capacity_tokens)
        self.assertEqual(m["requests"], 1)
        self.assertEqual(m["slo_met"], 1)
        self.assertEqual(m["recovery_wait_s"]["n"], 0)
        with self.assertRaises(ValueError):
            summarize(res, SLO, 1.0, 1.0)

    def test_profile_validation(self):
        with self.assertRaises(ValueError):
            HardwareProfile(ssd_read_bytes_per_s=0)
        with self.assertRaises(ValueError):
            HardwareProfile(prefetch_staging_fraction=1.5)
        with self.assertRaises(ValueError):
            SimRequest(0, 0.0, 16, 1, ((3, 1),))
        with self.assertRaises(ValueError):
            HardwareProfile(chunk_blocks=8.0)
        self.assertEqual(HardwareProfile().with_overrides(chunk_blocks=8.0, staging_bytes=8e9).chunk_blocks, 8)
        with self.assertRaises(ValueError):
            HardwareProfile().with_overrides(chunk_blocks=8.5)


class LinksSeeOnlyEligibleRequests(unittest.TestCase):
    def test_h2d_candidates_are_dispatched(self):
        seen = []

        class Spy(DemandFirstScheduler):
            def pick(self, link, candidates, now):
                if link is Link.H2D:
                    seen.extend(v.dispatched for v in candidates)
                return super().pick(link, candidates, now)

        res = blocked_pair(Spy())
        self.assertTrue(seen and all(seen))
        self.assertTrue(all(r.finish > 0 for r in res.records))


if __name__ == "__main__":
    unittest.main()
