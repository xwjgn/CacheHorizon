import dataclasses
import math
import unittest

from proj21_core.scheduling import (
    SCHEDULERS, WRITE, BandwidthBudgetScheduler, DeadlineScheduler, DemandFirstScheduler, EDFScheduler,
    Estimates, FixedWindowScheduler, Link, RecoveryView, SsdState, make_scheduler,
)

EST = Estimates(ssd_read_bytes_per_s=1e9, h2d_bytes_per_s=10e9, prefill_tokens_per_s=1e4,
                ssd_write_bytes_per_s=0.5e9)
BUFFER = 1000


def view(rid, *, due=10.0, dispatched=False, dispatch_time=None, queue_position=None,
         ssd=0, gpu_missing=0, prefill=0, arrival=0.0):
    return RecoveryView(rid=rid, arrival=arrival, due=due, input_tokens=1000, prefill_tokens=prefill,
                        dispatched=dispatched, dispatch_time=dispatch_time,
                        queue_position=queue_position, ssd_unread_bytes=ssd,
                        not_on_gpu_bytes=max(gpu_missing, ssd))


def bound(scheduler):
    scheduler.bind(EST)
    return scheduler


def ssd(backlog=0, inflow=0, staged=0, limit=100, op=None):
    return SsdState(write_backlog_bytes=backlog, write_buffer_bytes=BUFFER,
                    write_op_bytes=min(backlog, 100) if op is None else op, write_inflow_bytes=inflow,
                    prefetch_staged_bytes=staged, prefetch_limit_bytes=limit)


class Views(unittest.TestCase):
    def test_views_hold_no_future_information(self):
        names = {f.name for f in dataclasses.fields(RecoveryView)}
        self.assertFalse({"output_tokens", "output_length", "finish"} & names)

    def test_factory(self):
        self.assertEqual(set(SCHEDULERS), {"demand_first", "fixed_window", "edf", "deadline", "deadline_bw"})
        self.assertEqual(make_scheduler("fixed_window", window=3).window, 3)
        self.assertEqual(make_scheduler("edf", writes="share:0.5").describe(),
                         {"name": "edf", "writes": "share:0.5"})
        self.assertEqual(make_scheduler("fixed_window", window=4, writes="watermark:0.25").describe(),
                         {"name": "fixed_window", "writes": "watermark:0.25", "window": 4})
        self.assertEqual(EDFScheduler().describe(), {"name": "edf"})  # round-1 descriptions unchanged
        with self.assertRaises(ValueError):
            make_scheduler("sjf")
        with self.assertRaises(ValueError):
            FixedWindowScheduler(window=-1)
        with self.assertRaises(ValueError):
            DeadlineScheduler(horizon_s=0)
        for spec in ("bogus", "watermark", "watermark:0", "share:1.5", "share:x", "reads_first:0.5"):
            with self.assertRaises(ValueError, msg=spec):
                EDFScheduler(writes=spec)
        for kwargs in ({"write_guard": 0}, {"prefetch_yield": 0}, {"prefetch_budget": 1.5},
                       {"writes": "share:0.25"}):
            with self.assertRaises(ValueError, msg=kwargs):
                BandwidthBudgetScheduler(**kwargs)


class Baselines(unittest.TestCase):
    def test_demand_first_never_prefetches(self):
        s = bound(DemandFirstScheduler())
        queued = view(1, queue_position=0, ssd=10)
        self.assertIsNone(s.pick(Link.SSD_READ, [queued], 0.0))
        a = view(2, dispatched=True, dispatch_time=5.0, ssd=10)
        b = view(3, dispatched=True, dispatch_time=4.0, ssd=10)
        self.assertIs(s.pick(Link.SSD_READ, [queued, a, b], 6.0), b)

    def test_fixed_window_prefetches_only_inside_the_window(self):
        s = bound(FixedWindowScheduler(window=2))
        far = view(1, queue_position=2, ssd=10)
        near = view(2, queue_position=1, ssd=10)
        self.assertIs(s.pick(Link.SSD_READ, [far, near], 0.0), near)
        self.assertIsNone(s.pick(Link.SSD_READ, [far], 0.0))
        demand = view(3, dispatched=True, dispatch_time=0.0, ssd=10)
        self.assertIs(s.pick(Link.SSD_READ, [near, demand], 0.0), demand)
        self.assertIsNone(s.pick(Link.H2D, [near], 0.0))

    def test_edf_orders_by_due_only(self):
        s = bound(EDFScheduler())
        late = view(1, due=9.0, dispatched=True, dispatch_time=0.0)
        early = view(2, due=3.0, queue_position=5)
        self.assertIs(s.pick(Link.SSD_READ, [late, early], 0.0), early)


class Deadline(unittest.TestCase):
    def test_demand_before_prefetch(self):
        s = bound(DeadlineScheduler())
        urgent_queued = view(1, due=0.1, queue_position=0, ssd=10)
        relaxed_demand = view(2, due=100.0, dispatched=True, dispatch_time=0.0, ssd=10)
        self.assertIs(s.pick(Link.SSD_READ, [urgent_queued, relaxed_demand], 0.0), relaxed_demand)

    def test_least_slack_counts_remaining_cost(self):
        s = bound(DeadlineScheduler(hopeless_s=10.0))
        # Same due; the 2 GB request has 2 s less slack than the 10 MB one.
        small = view(1, due=5.0, dispatched=True, dispatch_time=0.0, ssd=10_000_000)
        large = view(2, due=5.0, dispatched=True, dispatch_time=0.0, ssd=2_000_000_000)
        self.assertIs(s.pick(Link.SSD_READ, [small, large], 0.0), large)
        self.assertAlmostEqual(s.demand_slack(small, 0.0), 5.0 - 0.01 - 0.001)

    def test_hopeless_requests_go_last_in_fifo_order(self):
        s = bound(DeadlineScheduler(hopeless_s=0.5))
        hopeless_old = view(1, due=0.0, dispatched=True, dispatch_time=1.0, ssd=1_000_000_000)
        hopeless_new = view(2, due=-5.0, dispatched=True, dispatch_time=2.0, ssd=1_000_000_000)
        feasible = view(3, due=50.0, dispatched=True, dispatch_time=3.0, ssd=1_000_000_000)
        self.assertIs(s.pick(Link.H2D, [hopeless_old, hopeless_new, feasible], 3.0), feasible)
        self.assertIs(s.pick(Link.H2D, [hopeless_new, hopeless_old], 3.0), hopeless_old)

    def test_prefetch_uses_predicted_dispatch_and_horizon(self):
        s = bound(DeadlineScheduler(horizon_s=3.0))
        for t in (0.0, 1.0, 2.0, 3.0):  # one dispatch per second
            s.on_dispatch(view(99), t)
        self.assertAlmostEqual(s.predicted_dispatch(view(1, queue_position=2), 3.0), 5.0)
        near_small = view(1, queue_position=1, ssd=100_000_000)      # eta 1 s, needs 0.1 s
        far_large = view(2, queue_position=2, ssd=1_500_000_000)     # eta 2 s, needs 1.5 s
        self.assertIs(s.pick(Link.SSD_READ, [near_small, far_large], 3.0), far_large)
        too_far = view(3, queue_position=10, ssd=10)
        self.assertIsNone(s.pick(Link.SSD_READ, [too_far], 3.0))
        self.assertIsNone(s.pick(Link.H2D, [near_small], 3.0))

    def test_without_history_prefetch_follows_queue_order(self):
        s = bound(DeadlineScheduler(horizon_s=1.0))
        self.assertIsNone(s.predicted_dispatch(view(1, queue_position=7), 4.0))
        front_small = view(1, queue_position=0, ssd=10)
        back_large = view(2, queue_position=5, ssd=5_000_000_000)
        self.assertIs(s.pick(Link.SSD_READ, [back_large, front_small], 4.0), front_small)
        self.assertTrue(math.isinf(DeadlineScheduler().horizon_s))


class WritePolicies(unittest.TestCase):
    def test_reads_first_is_the_round_one_rule(self):
        s = bound(DemandFirstScheduler())
        demand = view(1, dispatched=True, dispatch_time=0.0, ssd=10)
        queued = view(2, queue_position=0, ssd=10)
        self.assertIs(s.choose_ssd([demand], ssd(backlog=999), 0.0), demand)
        # The scheduler declines the read: write-back takes the SSD, or it idles.
        self.assertEqual(s.choose_ssd([queued], ssd(backlog=5), 0.0), WRITE)
        self.assertIsNone(s.choose_ssd([queued], ssd(backlog=0), 0.0))

    def test_watermark_writes_first_above_its_level(self):
        s = bound(EDFScheduler(writes="watermark:0.5"))
        demand = view(1, dispatched=True, dispatch_time=0.0, ssd=10)
        self.assertIs(s.choose_ssd([demand], ssd(backlog=499), 0.0), demand)
        self.assertEqual(s.choose_ssd([demand], ssd(backlog=500), 0.0), WRITE)

    def test_share_gives_writes_their_fraction_of_ssd_time(self):
        s = bound(EDFScheduler(writes="share:0.25"))
        demand = view(1, dispatched=True, dispatch_time=0.0, ssd=10)
        def run(choice_expected, backlog, write, seconds, backlog_after):
            choice = s.choose_ssd([demand], ssd(backlog=backlog), 0.0)
            if choice_expected == WRITE:
                self.assertEqual(choice, WRITE)
            else:
                self.assertIs(choice, demand)
            s.on_ssd_op(write, seconds, backlog_after)  # the caller issues the choice

        run(demand, 50, False, 0.3, 50)   # nothing owed yet
        run(WRITE, 50, True, 0.1, 40)     # 0 < 25 % of 0.3 s
        run(demand, 40, False, 0.3, 40)   # 0.1 s = 25 % of 0.4 s
        run(WRITE, 40, True, 0.1, 0)      # 0.1 < 25 % of 0.7 s; then drained: a new period
        run(demand, 10, False, 0.3, 10)

    def test_share_ignores_time_a_class_had_the_ssd_alone(self):
        s = bound(DemandFirstScheduler(writes="share:0.25"))
        queued = view(2, ssd=10)  # demand_first never prefetches it
        demand = view(1, dispatched=True, dispatch_time=0.0, ssd=10)
        # 10 s of write-back while no read was wanted, and a forced write the
        # caller reports without asking, build up no debt for write-back.
        for _ in range(10):
            self.assertEqual(s.choose_ssd([queued], ssd(backlog=500), 0.0), WRITE)
            s.on_ssd_op(True, 1.0, 500)
        s.on_ssd_op(True, 1.0, 500)  # forced
        self.assertIs(s.choose_ssd([demand], ssd(backlog=500), 0.0), demand)
        s.on_ssd_op(False, 0.3, 500)
        self.assertEqual(s.choose_ssd([demand], ssd(backlog=500), 0.0), WRITE)  # owed 25 % of 0.3 s


class BandwidthBudget(unittest.TestCase):
    def test_write_back_yields_to_demand_until_an_overflow_is_announced(self):
        s = bound(BandwidthBudgetScheduler(write_guard=0.8))
        relaxed = view(1, due=100.0, dispatched=True, dispatch_time=0.0, ssd=10)
        self.assertIs(s.choose_ssd([relaxed], ssd(backlog=700), 0.0), relaxed)
        # 700 queued + 200 announced >= 80 % of the buffer: the slack-rich read lets one write go.
        self.assertEqual(s.choose_ssd([relaxed], ssd(backlog=700, inflow=200), 0.0), WRITE)
        # A read without the slack for one write operation does not yield.
        tight = view(2, due=0.011, dispatched=True, dispatch_time=0.0, ssd=10_000_000)
        self.assertGreater(s.write_op_s(ssd(backlog=700)), s.demand_slack(tight, 0.0))
        self.assertIs(s.choose_ssd([relaxed, tight], ssd(backlog=700, inflow=200), 0.0), tight)
        self.assertIs(bound(BandwidthBudgetScheduler(write_guard=math.inf)).choose_ssd(
            [relaxed], ssd(backlog=999, inflow=10**9), 0.0), relaxed)

    def test_prefetch_uses_only_the_bandwidth_and_staging_left(self):
        s = bound(BandwidthBudgetScheduler(prefetch_yield=0.5, prefetch_budget=0.5))
        queued = view(1, queue_position=0, ssd=10)
        self.assertIs(s.choose_ssd([queued], ssd(backlog=499), 0.0), queued)
        self.assertEqual(s.choose_ssd([queued], ssd(backlog=500), 0.0), WRITE)
        # Budget spent: write-back if any, otherwise wait.
        self.assertEqual(s.choose_ssd([queued], ssd(backlog=10, staged=50, limit=100), 0.0), WRITE)
        self.assertIsNone(s.choose_ssd([queued], ssd(backlog=0, staged=50, limit=100), 0.0))
        demand = view(2, dispatched=True, dispatch_time=0.0, ssd=10)
        self.assertIs(s.choose_ssd([queued, demand], ssd(backlog=600), 0.0), demand)

    def test_describe(self):
        d = BandwidthBudgetScheduler(write_guard=math.inf, prefetch_yield=0.25).describe()
        self.assertEqual((d["name"], d["write_guard"], d["prefetch_yield"], d["prefetch_budget"]),
                         ("deadline_bw", None, 0.25, 1.0))


if __name__ == "__main__":
    unittest.main()
