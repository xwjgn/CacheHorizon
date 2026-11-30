import dataclasses
import math
import unittest

from proj21_core.scheduling import (
    SCHEDULERS, DeadlineScheduler, DemandFirstScheduler, EDFScheduler, Estimates, FixedWindowScheduler,
    Link, RecoveryView, make_scheduler,
)

EST = Estimates(ssd_read_bytes_per_s=1e9, h2d_bytes_per_s=10e9, prefill_tokens_per_s=1e4)


def view(rid, *, due=10.0, dispatched=False, dispatch_time=None, queue_position=None,
         ssd=0, gpu_missing=0, prefill=0, arrival=0.0):
    return RecoveryView(rid=rid, arrival=arrival, due=due, input_tokens=1000, prefill_tokens=prefill,
                        dispatched=dispatched, dispatch_time=dispatch_time,
                        queue_position=queue_position, ssd_unread_bytes=ssd,
                        not_on_gpu_bytes=max(gpu_missing, ssd))


def bound(scheduler):
    scheduler.bind(EST)
    return scheduler


class Views(unittest.TestCase):
    def test_views_hold_no_future_information(self):
        names = {f.name for f in dataclasses.fields(RecoveryView)}
        self.assertFalse({"output_tokens", "output_length", "finish"} & names)

    def test_factory(self):
        self.assertEqual(set(SCHEDULERS), {"demand_first", "fixed_window", "edf", "deadline"})
        self.assertEqual(make_scheduler("fixed_window", window=3).window, 3)
        with self.assertRaises(ValueError):
            make_scheduler("sjf")
        with self.assertRaises(ValueError):
            FixedWindowScheduler(window=-1)
        with self.assertRaises(ValueError):
            DeadlineScheduler(horizon_s=0)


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


if __name__ == "__main__":
    unittest.main()
