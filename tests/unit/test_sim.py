import math
import unittest

from proj21_core.scheduling import (
    WRITE, BandwidthBudgetScheduler, DeadlineScheduler, DemandFirstScheduler, EDFScheduler,
    FixedWindowScheduler, Link, RecoveryScheduler,
)
from proj21_core.sim import (
    HardwareProfile, SimRequest, Simulator, SloSpec, percentile, simulate, summarize, weighted_percentile,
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
        small_buffer = HW.with_overrides(writeback_buffer_bytes=3 * MB)
        preempted = 0
        for scheduler, hw in ((DemandFirstScheduler(), HW), (FixedWindowScheduler(), HW), (EDFScheduler(), HW),
                              (DeadlineScheduler(), HW), (BandwidthBudgetScheduler(), HW),
                              (EDFScheduler(writes="watermark:0.5"), small_buffer),
                              (FixedWindowScheduler(writes="share:0.5"), small_buffer),
                              (BandwidthBudgetScheduler(write_guard=0.5, prefetch_yield=0.25,
                                                        prefetch_budget=0.5), small_buffer)):
            res = simulate(work, scheduler, hw, SLO)
            ssd = sum(b for r in work for t, b in r.segments if t == 2) * HW.block_bytes
            cpu = sum(b for r in work for t, b in r.segments if t == 1) * HW.block_bytes
            c = res.counters
            # A preempted request recovers its prefix again.
            self.assertEqual(c["ssd_read_bytes"], ssd + c["readmit_ssd_bytes"])
            self.assertEqual(c["h2d_bytes"], ssd + cpu + c["readmit_ssd_bytes"] + c["readmit_cpu_bytes"])
            self.assertEqual(c["ssd_write_bytes"], sum(r.ssd_write_blocks for r in work) * HW.block_bytes)
            produced = sum(n for _, _, n in res.tpot_samples) + len(work)
            self.assertEqual(produced, sum(r.output_tokens for r in res.records))
            self.assertLessEqual(c["kv_peak_tokens"], HW.kv_capacity_tokens)
            for r in res.records:
                self.assertTrue(r.arrival <= r.dispatch <= r.ready <= r.first_token <= r.finish)
            preempted += c["preemptions"]
        self.assertGreater(preempted, 0)  # the workload exercises preemption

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
        c = res.counters
        self.assertEqual((c["oversize_requests"], c["kv_overrun_episodes"], c["kv_peak_tokens"]), (1, 1, 5001))


def write_then_read(scheduler, buffer_mb):
    """Request 0 demotes 20 MB at its first token (0.17 s); request 1 needs 4 MB from SSD at 0.2 s."""
    first = req(0, 0.0, input_tokens=160, output=1, writes=20)
    second = req(1, 0.2, input_tokens=160, output=1, segments=[(2, 4)])
    hw = HW.with_overrides(writeback_buffer_bytes=buffer_mb * MB)
    return simulate([first, second], scheduler, hw, SLO)


class WriteBack(unittest.TestCase):
    def test_full_buffer_forces_writes_for_every_scheduler(self):
        # Writes of 4 MB take 0.04 s. With a 8 MB buffer the backlog must fall below 8 MB
        # before any read: writes at 0.17, 0.21, 0.25, 0.29, then the read at 0.33.
        for scheduler in (DemandFirstScheduler(), EDFScheduler(), BandwidthBudgetScheduler()):
            res = write_then_read(scheduler, 8)
            self.assertAlmostEqual(res.records[1].recovery_wait, 0.13 + 0.04 + 0.004, places=6)
            self.assertEqual(res.counters["ssd_forced_write_ops"], 3)  # those while a read waited
        roomy = write_then_read(EDFScheduler(), 1 << 20)
        self.assertAlmostEqual(roomy.records[1].recovery_wait, 0.01 + 0.04 + 0.004, places=6)
        self.assertEqual(roomy.counters["ssd_forced_write_ops"], 0)

    def test_forced_writes_count_only_when_a_read_could_start(self):
        # Request 1 (dispatched at 0) reads two 4 MB chunks into the 8 MB of
        # staging by 0.08 s; the slow H2D (1 MB/s) keeps them there for 4 s,
        # so its third chunk cannot start. The 20 MB of write-back arriving
        # at 0.17 s hits the 8 MB limit four times while that read is pending
        # but not startable: no forced write counts.
        hw = HW.with_overrides(writeback_buffer_bytes=8 * MB, staging_bytes=8 * MB, h2d_bytes_per_s=MB)
        work = [req(0, 0.0, input_tokens=160, output=1, writes=20),
                req(1, 0.0, input_tokens=320, output=1, segments=[(2, 12)])]
        res = simulate(work, EDFScheduler(), hw, SLO)
        self.assertEqual(res.counters["ssd_write_bytes"], 20 * MB)
        self.assertEqual(res.counters["ssd_forced_write_ops"], 0)

    def test_watermark_drains_before_reading(self):
        # 16 MB buffer: forced down to 12 MB by 0.25 s; reads first then reads at 0.25,
        # the 4 MB watermark keeps writing until the backlog is empty at 0.37.
        eager = write_then_read(DemandFirstScheduler(writes="watermark:0.25"), 16).records[1]
        lazy = write_then_read(DemandFirstScheduler(), 16).records[1]
        self.assertAlmostEqual(lazy.recovery_wait, 0.05 + 0.04 + 0.004, places=6)
        self.assertAlmostEqual(eager.recovery_wait, 0.17 + 0.04 + 0.004, places=6)

    def test_announced_write_back_reaches_the_scheduler(self):
        seen = []

        class Spy(EDFScheduler):
            def choose_ssd(self, candidates, ssd, now):
                seen.append((now, ssd.write_inflow_bytes, ssd.write_backlog_bytes))
                return super().choose_ssd(candidates, ssd, now)

        # Request 0 holds 900 KV tokens and prefills for 0.91 s; its 5 MB of
        # write-back is announced from its dispatch on.
        work = [req(0, 0.0, input_tokens=900, output=1, writes=5),
                req(1, 0.1, input_tokens=50, output=1, segments=[(2, 4)])]
        sim = Simulator(work, Spy(), HW, SLO)
        res = sim.run()
        self.assertIn((0.1, 5 * MB, 0), seen)
        self.assertEqual(sim.write_inflow, 0)
        self.assertEqual(res.counters["ssd_write_bytes"], 5 * MB)

    def test_deadline_bw_with_its_mechanisms_off_is_round_one_deadline(self):
        # Requests queue for KV space (prefetch while queued), demand reads
        # and write-back share the SSD, and the 8 MB buffer overflows.
        work = [req(i, 0.05 * i, input_tokens=320, output=4, segments=[(1, 2), (2, 8 + i % 3)],
                    writes=6 if i % 2 else 0) for i in range(12)]
        hw = HW.with_overrides(writeback_buffer_bytes=8 * MB)

        def outcome(scheduler):
            res = simulate(work, scheduler, hw, SLO)
            counters = {k: v for k, v in res.counters.items() if k != "scheduler_seconds"}
            return [(r.rid, r.dispatch, r.ready, r.first_token, r.finish, r.prefetched_bytes)
                    for r in res.records], counters

        records, counters = outcome(DeadlineScheduler())
        self.assertGreater(counters["ssd_prefetch_read_bytes"], 0)
        self.assertGreater(counters["ssd_forced_write_ops"], 0)
        off = BandwidthBudgetScheduler(write_guard=math.inf, prefetch_yield=1.0, prefetch_budget=1.0)
        self.assertEqual(outcome(off), (records, counters))
        on = BandwidthBudgetScheduler(write_guard=1.0, prefetch_yield=0.5, prefetch_budget=0.5)
        self.assertNotEqual(outcome(on)[0], records)  # the comparison can tell them apart

    def test_a_write_needs_a_backlog(self):
        class Writer(EDFScheduler):
            def choose_ssd(self, candidates, ssd, now):
                return WRITE

        with self.assertRaises(RuntimeError):
            simulate([req(0, 0.0, segments=[(2, 1)])], Writer(), HW, SLO)


class KvCapacity(unittest.TestCase):
    """Decode growth is bounded by the KV space (external review, 2026-12-01)."""

    def test_decode_growth_preempts_instead_of_overrunning(self):
        # The review's example: capacity 100, 80+20 and 20+80 tokens arrive
        # together. Both prompts fit (request 0 prefills in two 40-token
        # iterations, so request 1 is admitted), their output does not.
        hw = HW.with_overrides(kv_capacity_tokens=100, max_batched_tokens=40)
        work = [req(0, 0.0, input_tokens=80, output=20), req(1, 0.0, input_tokens=20, output=80)]
        res = simulate(work, DemandFirstScheduler(), hw, SLO)
        c = res.counters
        self.assertLessEqual(c["kv_peak_tokens"], 100)
        self.assertEqual(c["kv_overrun_episodes"], 0)
        self.assertGreaterEqual(c["preemptions"], 1)
        late, = [r for r in res.records if r.preemptions]
        self.assertEqual(late.rid, 1)  # the most recently started one
        self.assertTrue(all(r.finish > 0 for r in res.records))
        self.assertEqual(sum(n for _, _, n in res.tpot_samples) + 2, 100)

    def test_the_last_running_request_overruns_and_is_counted(self):
        # Request 1 holds 70 tokens while it recovers 4 SSD blocks (0.044 s);
        # request 0 (30 tokens, prefilled 10 per iteration) is the only one
        # running when its first token (0.06 s) does not fit.
        hw = HW.with_overrides(kv_capacity_tokens=100, max_batched_tokens=10)
        work = [req(0, 0.0, input_tokens=30, output=30),
                req(1, 0.0, input_tokens=70, output=1, segments=[(2, 4)])]
        res = simulate(work, DemandFirstScheduler(), hw, SLO)
        c = res.counters
        self.assertEqual(c["kv_overrun_episodes"], 1)
        self.assertGreater(c["kv_overrun_s"], 0)
        self.assertGreater(c["kv_peak_tokens"], 100)

    def test_preempted_request_reloads_its_prefix_and_resumes(self):
        # Request 1 reuses 4 SSD blocks (64 tokens) and decodes 60 tokens;
        # request 0 started first and keeps growing, so request 1 is
        # preempted: it reads its SSD prefix again, re-prefills prompt +
        # generated tokens and resumes. Re-dispatched while request 0 still
        # grows, it is preempted a second time right after its reload, and
        # request 0, alone, overruns meanwhile (counted).
        hw = HW.with_overrides(kv_capacity_tokens=200)
        work = [req(0, 0.0, input_tokens=60, output=70),
                req(1, 0.0, input_tokens=80, output=60, segments=[(2, 4)])]
        res = simulate(work, DemandFirstScheduler(), hw, SLO)
        r0, r1 = res.records
        c = res.counters
        self.assertEqual((r0.preemptions, r1.preemptions), (0, 2))
        self.assertEqual(c["readmit_ssd_bytes"], 8 * MB)
        self.assertEqual(c["ssd_read_bytes"], 12 * MB)
        self.assertAlmostEqual(r1.readmit_recovery_s, 2 * r1.recovery_wait, places=6)
        self.assertEqual((c["kv_peak_tokens"], c["kv_overrun_episodes"]), (205, 1))
        # TPOT covers the stall: one long inter-token sample.
        stall = max(d for _, d, n in res.tpot_samples if n == 1)
        self.assertGreater(stall, 0.1)
        self.assertAlmostEqual(r1.tpot_mean, (r1.finish - r1.first_token) / 59)
        self.assertGreater(c["readmit_prefill_tokens"], 0)
        self.assertEqual(sum(n for _, _, n in res.tpot_samples) + 2, 130)


class Metrics(unittest.TestCase):
    def test_percentiles(self):
        self.assertEqual(percentile([3, 1, 2, 4], 50), 2)
        self.assertEqual(percentile([3, 1, 2, 4], 99), 4)
        self.assertIsNone(percentile([], 50))
        self.assertEqual(weighted_percentile([(1.0, 98), (5.0, 2)], 95), 1.0)
        self.assertEqual(weighted_percentile([(1.0, 98), (5.0, 2)], 99), 5.0)

    def test_throughput_counts_tokens_produced_in_the_window(self):
        # Prefill of 100 tokens at 1 token/s: nothing
        # is produced in [0, 1) although 10 output tokens arrived there.
        hw = HW.with_overrides(prefill_tokens_per_s=1.0)
        res = simulate([req(0, 0.0, input_tokens=100, output=10)], DemandFirstScheduler(), hw, SLO)
        m = summarize(res, SLO, 0.0, 1.0, hw.kv_capacity_tokens)
        self.assertEqual(m["arrived_output_tokens_per_s"], 10.0)
        self.assertEqual(m["output_throughput_tokens_per_s"], 0.0)
        whole = summarize(res, SLO, 0.0, res.end_time + 1, hw.kv_capacity_tokens)
        self.assertAlmostEqual(whole["output_throughput_tokens_per_s"] * (res.end_time + 1), 10)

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
