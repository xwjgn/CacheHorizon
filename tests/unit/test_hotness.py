"""Heat from real accesses: formulas, ranged vs keyed recording, replay from a log."""

from pathlib import Path
import random
import tempfile
import unittest

from proj21_core.hotness import HotnessMonitor
from proj21_core.telemetry import Kind, Telemetry, read_events


def brute_heat(accesses, now, half_life):
    """(reads, writes, first, last, crf, rate) from a list of (step, write)."""
    if not accesses:
        return 0, 0, None, None, 0.0, 0.0
    d = 2.0 ** (-1.0 / half_life)
    crf = sum(d ** (now - t) for t, _ in accesses)
    first = min(t for t, _ in accesses)
    norm = sum(d ** s for s in range(now - first + 1))
    return (sum(1 for _, w in accesses if not w), sum(1 for _, w in accesses if w), first,
            max(t for t, _ in accesses), crf, crf / norm)


class KeyedHeat(unittest.TestCase):
    def test_formula(self):
        monitor = HotnessMonitor(half_life=2.0)
        monitor.access("a")
        monitor.advance(2)
        monitor.access("a", op=Kind.WRITE)
        monitor.advance(1)
        heat = monitor.heat("a")
        reads, writes, first, last, crf, rate = brute_heat([(0, False), (2, True)], 3, 2.0)
        self.assertEqual((heat.reads, heat.writes, heat.first, heat.last), (reads, writes, first, last))
        self.assertAlmostEqual(heat.crf, crf)
        self.assertAlmostEqual(heat.rate, rate)
        self.assertEqual((heat.age, heat.recency, heat.accesses), (3, 1, 2))
        self.assertIn("1 reads + 1 writes", heat.explain())

    def test_every_step_access_has_rate_one_at_any_age(self):
        monitor = HotnessMonitor(half_life=4.0)
        for _ in range(50):
            monitor.access("hot")
            if monitor.step % 10 == 0:
                monitor.access("warm")
            monitor.advance()
        monitor.access("hot")
        monitor.access("new")
        self.assertAlmostEqual(monitor.heat("hot").rate, 1.0)
        self.assertAlmostEqual(monitor.heat("new").rate, 1.0)  # benefit of the doubt, decays if unused
        self.assertLess(monitor.heat("warm").rate, 0.5)
        self.assertEqual(monitor.heat("never").rate, 0.0)
        self.assertIn("never accessed", monitor.heat("never").explain())

    def test_touch_is_not_an_access(self):
        monitor = HotnessMonitor()
        monitor.touch("a")
        monitor.touch("a")
        monitor.access("b")
        self.assertEqual(monitor.touches, 2)
        self.assertEqual(monitor.heat("a").accesses, 0)
        self.assertEqual(monitor.profile()[(None, None)].touches, 2)
        with self.assertRaises(ValueError):
            monitor.access("a", op=Kind.TOUCH)

    def test_layer_and_head_keys_are_separate(self):
        monitor = HotnessMonitor()
        monitor.access("p", layer=0, head=1)
        monitor.access("p", layer=0, head=1)
        monitor.access("p", layer=1)
        self.assertEqual(monitor.heat("p", layer=0, head=1).reads, 2)
        self.assertEqual(monitor.heat("p", layer=1).reads, 1)
        self.assertEqual(monitor.heat("p").reads, 0)
        self.assertEqual(set(monitor.head_profile(0)), {1})


class RangedHeat(unittest.TestCase):
    def test_matches_per_block_brute_force(self):
        rng = random.Random(7)
        for _ in range(200):
            half_life = rng.choice([1.0, 3.0, 16.0])
            monitor = HotnessMonitor(half_life)
            accesses = {}
            for _ in range(rng.randint(1, 30)):
                for _ in range(rng.randint(0, 3)):
                    lo = rng.randint(0, 10)
                    hi = rng.randint(lo, 12)
                    write = rng.random() < 0.3
                    monitor.access_range(2, lo, hi, op=Kind.WRITE if write else Kind.READ, head=1)
                    for block in range(lo, hi):
                        accesses.setdefault(block, []).append((monitor.step, write))
                monitor.advance(rng.randint(0, 2))
            heats = monitor.stream_heats(2, 1)
            self.assertEqual(len(heats), monitor.stream_end(2, 1))
            for heat in heats:
                reads, writes, first, last, crf, rate = brute_heat(accesses.get(heat.block, []), monitor.step,
                                                                   half_life)
                self.assertEqual((heat.reads, heat.writes, heat.first, heat.last), (reads, writes, first, last))
                self.assertAlmostEqual(heat.crf, crf, delta=1e-9 * max(1.0, crf))
                self.assertAlmostEqual(heat.rate, rate, delta=1e-9 * max(1.0, rate))
                self.assertEqual(monitor.heat(heat.block, layer=2, head=1), heat)

    def test_decode_pattern(self):
        """Mode B's pattern: each forward reads every block of the layer and
        writes the tail. Full blocks converge to rate 1; the tail is hotter."""
        monitor = HotnessMonitor(half_life=8.0)
        length = 0
        for step in range(200):
            if step:
                monitor.advance()
            new = 40 if step == 0 else 1
            start = length
            length += new
            blocks = -(-length // 16)
            monitor.access_range(0, 0, blocks)
            monitor.access_range(0, start // 16, blocks, op=Kind.WRITE)
        heats = monitor.stream_heats(0)
        self.assertEqual(len(heats), -(-length // 16))
        self.assertTrue(all(abs(h.rate - 1.0) < 1e-3 for h in heats[:8]))
        self.assertGreater(heats[-1].rate, 1.5)  # read and written every step
        profile = monitor.layer_profile()[0]
        self.assertEqual(profile.blocks, len(heats))
        self.assertEqual(profile.max_rate, heats[-1].rate)
        monitor.advance()  # the next forward, before its accesses: every full block decays alike
        for heat in monitor.stream_heats(0)[:8]:
            self.assertAlmostEqual(heat.rate, 2.0 ** (-1 / 8.0), places=3)

    def test_long_runs_rebase_without_overflow(self):
        monitor = HotnessMonitor(half_life=1.0)
        for step in range(3000):
            monitor.advance(1 if step else 0)
            monitor.access_range(0, 0, 3)
        heat = monitor.heat(1, layer=0)
        self.assertEqual(heat.reads, 3000)
        self.assertAlmostEqual(heat.rate, 1.0, places=6)

    def test_forget_drops_a_stream(self):
        monitor = HotnessMonitor()
        monitor.access_range(4, 0, 2)
        monitor.forget(4)
        self.assertEqual(monitor.streams(), [])
        self.assertEqual(monitor.heat(0, layer=4).accesses, 0)

    def test_bad_range(self):
        with self.assertRaises(ValueError):
            HotnessMonitor().access_range(0, 3, 1)
        with self.assertRaises(ValueError):
            HotnessMonitor(half_life=0)


class Replay(unittest.TestCase):
    def test_reusing_a_forgotten_stream_starts_new_heat(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            with Telemetry("debug", path=path) as telemetry:
                online = HotnessMonitor(telemetry=telemetry)
                for _ in range(3):
                    online.access_range(4, 0, 2, head=1)
                online.access_range(4, 0, 1, head=2)
                online.access("key", layer=4, head=1)
                online.touch(layer=4, head=1, lo=0, hi=2)
                online.forget(4, 1)
                online.advance(10)
                online.access_range(4, 0, 1, op=Kind.WRITE, head=1)
            replayed = HotnessMonitor.replay(read_events(path))
        current = online.heat(0, layer=4, head=1)
        self.assertEqual((current.reads, current.writes, current.first, current.rate), (0, 1, 10, 1.0))
        self.assertEqual(replayed.stream_heats(4, 1), [current])
        self.assertEqual(replayed.profile(), online.profile())
        self.assertEqual(replayed.heat(0, layer=4, head=2).reads, 1)
        self.assertEqual(replayed.heat("key", layer=4, head=1).reads, 1)

    def test_debug_log_replays_to_the_same_heat(self):
        rng = random.Random(3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            with Telemetry("debug", path=path) as telemetry:
                online = HotnessMonitor(5.0, telemetry=telemetry)
                for _ in range(60):
                    online.access_range(rng.randint(0, 2), 0, rng.randint(1, 6), head=rng.choice([None, 0]))
                    online.access(rng.choice("abc"), op=rng.choice([Kind.READ, Kind.WRITE]), layer=1)
                    if rng.random() < 0.2:
                        online.touch(rng.choice("abc"))
                    online.advance(rng.randint(0, 2))
            replayed = HotnessMonitor.replay(read_events(path), half_life=5.0)
        self.assertEqual(replayed.step, online.step)
        self.assertEqual(replayed.touches, online.touches)
        self.assertEqual(sorted(online.keyed_heats(), key=str), sorted(replayed.keyed_heats(), key=str))
        for layer, head in online.streams():
            self.assertEqual(online.stream_heats(layer, head), replayed.stream_heats(layer, head))
        self.assertEqual(online.profile(), replayed.profile())

    def test_replay_refuses_events_out_of_step(self):
        from proj21_core.telemetry import Event

        monitor = HotnessMonitor()
        with self.assertRaises(ValueError):
            monitor.record(Event(Kind.READ, 2, block="a"))
        monitor.record(Event(Kind.TRANSFER, 9, cause="load"))  # no heat: ignored


if __name__ == "__main__":
    unittest.main()
