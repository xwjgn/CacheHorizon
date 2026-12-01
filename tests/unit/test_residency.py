"""``proj21_hf.residency``: B3's byte formulas and the joint choice (stdlib only)."""

import itertools
import random
import unittest

from proj21_hf.residency import (Geometry, Link, cache_bytes, choose, chunks, gather_bytes, spread, traffic,
                                 traffic_of)

GIB = 1 << 30


def brute_force(geometry, prompt, new, chunk, resident):
    """Replay the forwards one update at a time: every streaming layer loads
    its history and writes back the new tokens."""
    h2d = d2h = 0
    history = 0
    for size in chunks(prompt, chunk) + [1] * (new - 1):
        for layer in range(geometry.layers - resident):
            h2d += history * geometry.bytes_per_token
            d2h += size * geometry.bytes_per_token
        history += size
    return h2d, d2h


class Formulas(unittest.TestCase):
    def test_execution_plan_table(self):
        """EXECUTION_PLAN section 4: Qwen3-4B, 36 layers, 144 KiB/token, C = 8192."""
        geometry = Geometry(layers=36, bytes_per_token=147456 // 36, block_tokens=16)
        table = {8192: (1.125, 0), 32768: (4.5, 6.75), 65536: (9, 31.5), 98304: (13.5, 74.25),
                 131072: (18, 135), 196608: (27, 310.5), 262144: (36, 558)}
        for prompt, (kv, reread) in table.items():
            flow = traffic(geometry, prompt, 1, 8192, 0)
            self.assertEqual(flow.d2h_prefill, kv * GIB)
            self.assertEqual(flow.h2d_prefill, reread * GIB)
            self.assertEqual((flow.h2d_decode, flow.d2h_decode, flow.decode_steps), (0, 0, 0))
        # decode H2D per step is about q x T, summed over streaming layers only
        flow = traffic(geometry, 32768, 2, 8192, 12)
        self.assertEqual(flow.h2d_last_step, 24 * 4096 * 32768)

    def test_against_a_replay(self):
        rng = random.Random(7)
        for _ in range(200):
            geometry = Geometry(layers=rng.randint(1, 6), bytes_per_token=rng.choice([64, 128, 4096]),
                                block_tokens=rng.choice([1, 4, 16]))
            prompt, new = rng.randint(1, 300), rng.randint(1, 20)
            chunk, resident = rng.randint(1, 350), rng.randint(0, geometry.layers)
            flow = traffic(geometry, prompt, new, chunk, resident)
            self.assertEqual((flow.h2d, flow.d2h), brute_force(geometry, prompt, new, chunk, resident))

    def test_explicit_schedules(self):
        """Transformers 4.5x: chunks of all but the last prompt token, then that token alone."""
        geometry = Geometry(layers=4, bytes_per_token=8, block_tokens=4)
        rng = random.Random(11)
        for _ in range(200):
            prompt, new, chunk = rng.randint(2, 200), rng.randint(1, 9), rng.randint(1, 64)
            resident = rng.randint(0, 4)
            lengths = chunks(prompt - 1, chunk) + [1] * new
            flow = traffic_of(geometry, lengths, len(lengths) - new + 1, resident)
            h2d, d2h = brute_force(geometry, prompt - 1, new + 1, chunk, resident)
            self.assertEqual((flow.h2d, flow.d2h), (h2d, d2h))
            self.assertEqual(flow.d2h_prefill, prompt * (4 - resident) * 8)
            self.assertEqual(flow.decode_steps, new - 1)
        same = traffic(geometry, 50, 4, 16, 1)
        self.assertEqual(traffic_of(geometry, [16, 16, 16, 2, 1, 1, 1], 4, 1), same)
        with self.assertRaises(ValueError):
            traffic_of(geometry, [4, 4], 0, 0)

    def test_chunks(self):
        self.assertEqual(chunks(19, 7), [7, 7, 5])
        self.assertEqual(chunks(19, 19), [19])
        self.assertEqual(chunks(19, 100), [19])
        with self.assertRaises(ValueError):
            chunks(0, 4)

    def test_cache_bytes(self):
        geometry = Geometry(layers=4, bytes_per_token=100, block_tokens=3, alignment=256)
        self.assertEqual(geometry.block_bytes, 512)  # 300 rounded up to the alignment
        slot, region = cache_bytes(geometry, 10, 3, 2)  # 12 tokens: 4 blocks
        self.assertEqual((slot, region), (4 * 512, 2 * 4 * 512))
        self.assertEqual(cache_bytes(geometry, 10, 3, 4)[0], 256)  # all resident: token slots
        self.assertEqual(gather_bytes(geometry, 10, 3), 2 * 12 * 100)  # exact, not rounded to blocks

    def test_spread(self):
        self.assertEqual(spread(4, 2), (1, 3))
        self.assertEqual(spread(6, 0), ())
        self.assertEqual(spread(5, 5), (0, 1, 2, 3, 4))
        for layers in range(1, 40):
            for count in range(layers + 1):
                chosen = spread(layers, count)
                self.assertEqual(len(chosen), count)
                self.assertEqual(len(set(chosen)), count)
                if count:
                    gaps = [b - a for a, b in zip((-1,) + chosen, chosen + (layers,))]
                    self.assertLessEqual(max(gaps) - min(gaps[1:-1] or [max(gaps)]), 2)


class Choice(unittest.TestCase):
    GEOMETRY = Geometry(layers=8, bytes_per_token=1024, block_tokens=16)
    PROMPT, NEW = 4096, 32
    LAYER = cache_bytes(GEOMETRY, PROMPT, NEW, 1)[1]
    GATHER = gather_bytes(GEOMETRY, PROMPT, NEW)  # about two layers: always on top of the buffers

    def all_options(self, budgets):
        """Every feasible (chunk, resident count) and its bytes."""
        for chunk, budget in budgets.items():
            for resident in range(self.GEOMETRY.layers + 1):
                slot, region = cache_bytes(self.GEOMETRY, self.PROMPT, self.NEW, resident)
                if 2 * slot + region + self.GATHER <= budget:
                    yield chunk, resident, traffic(self.GEOMETRY, self.PROMPT, self.NEW, chunk, resident)

    def test_gather_copies_are_counted(self):
        layer, gather = self.LAYER, self.GATHER
        self.assertEqual(gather, 2 * (self.PROMPT + self.NEW - 1) * 1024)
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, {512: 4 * layer + gather})
        self.assertEqual(len(plan.resident), 2)
        self.assertEqual((plan.buffer_bytes, plan.gather_bytes), (4 * layer, gather))
        self.assertEqual(plan.gpu_bytes, 4 * layer + gather)
        # without the room for the copies, the same budget holds one resident layer fewer
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, {512: 4 * layer + gather - 1})
        self.assertEqual(len(plan.resident), 1)

    def test_bytes_objective_is_the_minimum(self):
        layer = self.LAYER
        rng = random.Random(3)
        for _ in range(100):
            budgets = {chunk: rng.randint(2, 10) * layer + rng.randint(0, layer) + self.GATHER
                       for chunk in (256, 512, 1024, 2048, 4096)}
            plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, budgets)
            best = min(flow.total for _, _, flow in self.all_options(budgets))
            self.assertEqual(plan.traffic.total, best)
            self.assertLessEqual(plan.gpu_bytes, budgets[plan.chunk])
            self.assertEqual(plan.resident, spread(8, len(plan.resident)))

    def test_bigger_chunks_can_lose_their_resident_layers(self):
        """The joint trade-off: a bigger chunk re-reads less history but its
        workspace leaves room for fewer resident layers."""
        layer, gather = self.LAYER, self.GATHER
        budgets = {512: 8 * layer + gather, 4096: 2 * layer + gather}  # 512: two slots + 6 resident; 4096: none
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, budgets)
        self.assertEqual((plan.chunk, len(plan.resident)), (512, 6))
        self.assertLess(plan.traffic.total, traffic(self.GEOMETRY, self.PROMPT, self.NEW, 4096, 0).total)
        budgets = {512: 4 * layer + gather, 4096: 4 * layer + gather}  # same room: the bigger chunk wins
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, budgets)
        self.assertEqual((plan.chunk, len(plan.resident)), (4096, 2))

    def test_link_and_step_limit(self):
        layer, gather = self.LAYER, self.GATHER
        link = Link(h2d_bytes_per_s=20e9, d2h_bytes_per_s=10e9)
        budgets = {512: 8 * layer + gather, 1024: 6 * layer + gather, 4096: 3 * layer + gather}
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, budgets, link=link)
        seconds = [flow.h2d / 20e9 + flow.d2h / 10e9 for _, _, flow in self.all_options(budgets)]
        self.assertAlmostEqual(plan.traffic.h2d / 20e9 + plan.traffic.d2h / 10e9, min(seconds))
        # a decode step limit that only plans with at least 4 resident layers meet
        limit = traffic(self.GEOMETRY, self.PROMPT, self.NEW, 4096, 4).h2d_last_step / 20e9 + 4 * 1024 / 10e9
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, budgets, link=link, step_limit=limit)
        self.assertGreaterEqual(len(plan.resident), 4)
        self.assertLessEqual(plan.step_seconds, limit)
        with self.assertRaises(ValueError):
            choose(self.GEOMETRY, self.PROMPT, self.NEW, budgets, step_limit=1.0)

    def test_nothing_fits(self):
        layer, gather = self.LAYER, self.GATHER
        with self.assertRaises(ValueError):
            choose(self.GEOMETRY, self.PROMPT, self.NEW, {512: 2 * layer + gather - 1})
        plan = choose(self.GEOMETRY, self.PROMPT, self.NEW, {512: 2 * layer + gather})
        self.assertEqual(plan.resident, ())
        everything = choose(self.GEOMETRY, self.PROMPT, self.NEW, {512: 8 * layer + 512 + gather})
        self.assertEqual((len(everything.resident), everything.traffic.total), (8, 0))


if __name__ == "__main__":
    unittest.main()
