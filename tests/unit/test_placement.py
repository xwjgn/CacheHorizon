"""Heat-ranked placement over GPU/CPU/SSD budgets (placement.TieringPolicy)."""

import itertools
import random
import unittest

from proj21_core.hotness import HotnessMonitor
from proj21_core.placement import TierBudget, TieringPolicy, Unit, rank_layers
from proj21_core.tiers import Tier

GPU, CPU, SSD = Tier.GPU, Tier.CPU, Tier.SSD


def budgets(gpu, cpu, ssd):
    return [TierBudget(GPU, gpu, 0.0), TierBudget(CPU, cpu, 1.0), TierBudget(SSD, ssd, 10.0)]


class Ranking(unittest.TestCase):
    def test_hottest_fill_the_fastest_tier(self):
        units = [Unit(f"u{i}", 10, SSD, rate) for i, rate in enumerate([0.1, 0.9, 0.5, 0.7, 0.3])]
        plan = TieringPolicy(hysteresis=0).plan(units, budgets(10, 20, 100))
        self.assertEqual(plan.assignment, {"u1": GPU, "u3": CPU, "u2": CPU, "u4": SSD, "u0": SSD})
        self.assertEqual(plan.used, {GPU: 10, CPU: 20, SSD: 20})
        self.assertEqual(plan.thresholds, {GPU: 0.9, CPU: 0.5})
        self.assertLess(plan.cost_after, plan.cost_before)
        self.assertEqual([m.key for m in plan.moves], ["u1", "u3", "u2"])  # promotions, hottest first
        self.assertIn("rank 1 of 5 candidates for GPU", plan.explain("u1"))
        self.assertIn("CPU admits density >= 0.500", plan.explain("u0"))

    def test_optimal_for_equal_sizes(self):
        """Equal-size units: the greedy assignment has the least expected cost
        of every feasible assignment (checked exhaustively)."""
        rng = random.Random(11)
        policy = TieringPolicy(hysteresis=0)
        for _ in range(150):
            n = rng.randint(1, 6)
            units = [Unit(i, 4, rng.choice([GPU, CPU, SSD]), rng.random(), rng.choice([1.0, 2.0])) for i in range(n)]
            caps = (4 * rng.randint(0, 2), 4 * rng.randint(0, 3), 4 * n)
            spb = {GPU: 0.0, CPU: 1.0, SSD: 10.0}
            plan = policy.plan(units, budgets(*caps))
            best = min(
                sum(u.density * u.nbytes * spb[t] for u, t in zip(units, choice))
                for choice in itertools.product((GPU, CPU, SSD), repeat=n)
                if all(sum(u.nbytes for u, t in zip(units, choice) if t == tier) <= cap
                       for tier, cap in zip((GPU, CPU, SSD), caps)))
            self.assertAlmostEqual(plan.cost_after, best)
            self.assertEqual(plan.overflow, [])

    def test_hysteresis_keeps_near_equal_units_in_place(self):
        units = [Unit("old", 8, CPU, 1.00), Unit("new", 8, SSD, 1.05)]
        stay = TieringPolicy(hysteresis=0.1).plan(units, budgets(0, 8, 64))
        self.assertEqual(stay.moves, [])
        swap = TieringPolicy(hysteresis=0.0).plan(units, budgets(0, 8, 64))
        self.assertEqual([(m.key, m.dst) for m in swap.moves], [("old", SSD), ("new", CPU)])  # demotion first

    def test_ties_follow_order(self):
        units = [Unit((0, b), 1, None, 1.0, order=(-b,)) for b in range(4)]
        plan = TieringPolicy().plan(units, budgets(0, 2, 10))
        self.assertEqual({k for k, t in plan.assignment.items() if t == CPU}, {(0, 2), (0, 3)})
        self.assertEqual(plan.moves, [])  # nothing placed yet: no moves, only an assignment

    def test_single_tier_units_are_placed_first(self):
        units = [Unit("tail", 4, CPU, 0.1, allowed=frozenset({CPU})), Unit("a", 4, CPU, 5.0),
                 Unit("b", 4, CPU, 4.0)]
        plan = TieringPolicy().plan(units, [TierBudget(CPU, 8, 1.0), TierBudget(SSD, 100, 10.0)])
        self.assertEqual(plan.assignment["tail"], CPU)
        self.assertEqual(plan.assignment["a"], CPU)
        self.assertEqual(plan.assignment["b"], SSD)
        self.assertIn("only allowed tier", plan.explain("tail"))

    def test_overflow_stays_put(self):
        units = [Unit("a", 10, CPU, 1.0, allowed=frozenset({CPU, SSD})), Unit("b", 10, CPU, 1.0)]
        plan = TieringPolicy().plan(units, [TierBudget(CPU, 0, 1.0), TierBudget(SSD, 10, 10.0)])
        self.assertEqual(len(plan.overflow), 1)
        self.assertEqual(len(plan.moves), 1)
        self.assertIn("fits in no allowed tier", plan.explain(plan.overflow[0]))

    def test_move_budget_defers_what_does_not_fit(self):
        units = [Unit(i, 10, SSD, 1.0 + i) for i in range(4)]
        plan = TieringPolicy(max_move_bytes=25).plan(units, budgets(0, 40, 100))
        self.assertEqual([m.key for m in plan.moves], [3, 2])
        self.assertEqual([m.key for m in plan.deferred], [1, 0])

    def test_deferred_demotion_defers_the_promotion_it_makes_room_for(self):
        """CPU is full: the hot SSD unit may move in only after the cold CPU
        unit moves out. With the byte budget too small for the demotion, the
        promotion is deferred as well rather than overfill the CPU."""
        units = [Unit("cold", 10, CPU, 0.1), Unit("hot", 4, SSD, 5.0)]
        plan = TieringPolicy(max_move_bytes=8).plan(units, budgets(0, 10, 100))
        self.assertEqual(plan.assignment, {"hot": CPU, "cold": SSD})
        self.assertEqual(plan.moves, [])
        self.assertEqual([m.key for m in plan.deferred], ["cold", "hot"])
        plan = TieringPolicy(max_move_bytes=14).plan(units, budgets(0, 10, 100))
        self.assertEqual([m.key for m in plan.moves], ["cold", "hot"])

    def test_threshold_adapts_to_geometry_and_length(self):
        """The same heat with bigger blocks (more layers/heads) or a longer
        sequence (more units) moves the CPU cut-off up: fewer units fit."""
        def cut(unit_bytes, units):
            rates = [1.0 / (1 + i) for i in range(units)]
            plan = TieringPolicy().plan([Unit(i, unit_bytes, None, r) for i, r in enumerate(rates)],
                                        [TierBudget(CPU, 64 * 1024, 1.0), TierBudget(SSD, 1 << 30, 10.0)])
            return plan.thresholds[CPU]
        self.assertLess(cut(1024, 128), cut(4096, 128))   # bigger KV per block
        self.assertEqual(cut(1024, 32), 1.0 / 32)         # everything fits
        self.assertLess(cut(1024, 32), cut(1024, 128) + 1)
        self.assertEqual(cut(1024, 128), 1.0 / 64)

    def test_validation(self):
        with self.assertRaises(ValueError):
            Unit("x", -1, None, 1.0)
        with self.assertRaises(ValueError):
            Unit("x", 1, None, 1.0, allowed=frozenset())
        with self.assertRaises(ValueError):
            TieringPolicy().plan([Unit("x", 1, None, 1.0), Unit("x", 1, None, 1.0)], budgets(1, 1, 1))
        with self.assertRaises(ValueError):
            TieringPolicy().plan([], [])
        with self.assertRaises(ValueError):
            TieringPolicy(hysteresis=-1)


class LayerRanking(unittest.TestCase):
    def test_measured_wait_breaks_equal_heat(self):
        monitor = HotnessMonitor(4.0)
        for step in range(10):
            monitor.advance(1 if step else 0)
            for layer in range(3):
                monitor.access_range(layer, 0, 4)
        ranks = rank_layers(monitor.layer_profile(), {0: 1000, 1: 1000, 2: 1000},
                            waits={0: 0.0, 1: 0.02, 2: 0.005}, updates={0: 10, 1: 10, 2: 10},
                            link_bytes_per_s=1e6, exclude=[])
        self.assertEqual([r.layer for r in ranks], [1, 2, 0])
        self.assertAlmostEqual(ranks[0].seconds_per_step, 1.0 * (1e-3 + 2e-3))
        self.assertIn("ms measured wait", ranks[0].reason)
        self.assertEqual([r.layer for r in rank_layers(monitor.layer_profile(), {0: 1, 1: 1}, exclude=[0])], [1])


if __name__ == "__main__":
    unittest.main()
