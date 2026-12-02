"""Telemetry events and the off / benchmark / debug levels (ARCHITECTURE section 5)."""

from pathlib import Path
import tempfile
import unittest

from proj21_core.telemetry import Event, Kind, Level, Telemetry, read_events, summarize


def sample_events():
    return [
        Event(Kind.STEP, 1, time=0.5),
        Event(Kind.READ, 1, layer=0, lo=0, hi=4, tokens=60, nbytes=6000),
        Event(Kind.WRITE, 1, layer=0, lo=3, hi=4, tokens=1, nbytes=100),
        Event(Kind.READ, 1, block="key-a", nbytes=64),
        Event(Kind.TOUCH, 1, block="key-a"),
        Event(Kind.TRANSFER, 1, layer=0, nbytes=4096, src="CPU", dst="GPU", cause="load",
              demand=1.0, submit=1.0, done=1.00002, ready=1.00005),
        Event(Kind.TRANSFER, 1, layer=1, nbytes=4096, src="CPU", dst="GPU", cause="prefetch",
              demand=2.0, submit=1.5, done=1.6, ready=1.7),  # ready before demand: no wait
        Event(Kind.DECISION, 1, block="0:3", src="CPU", dst="SSD", cause="demote",
              detail={"reason": "cold", "density": 0.25}),
    ]


class EventTests(unittest.TestCase):
    def test_json_round_trip_keeps_every_field(self):
        for event in sample_events():
            back = Event.from_json(event.to_json())
            self.assertEqual(back, event)
            self.assertEqual(back.detail, event.detail)

    def test_defaults_are_omitted_from_json(self):
        self.assertEqual(Event(Kind.STEP, 3).to_json(), {"kind": "step", "step": 3})

    def test_range_and_block_rules(self):
        with self.assertRaises(ValueError):
            Event(Kind.READ, 0, lo=1)
        with self.assertRaises(ValueError):
            Event(Kind.READ, 0, lo=3, hi=2)
        with self.assertRaises(ValueError):
            Event(Kind.READ, 0, block="a", lo=0, hi=1)
        self.assertIs(Event("read", 0).kind, Kind.READ)

    def test_wait_is_ready_minus_demand_never_negative(self):
        events = sample_events()
        self.assertAlmostEqual(events[5].wait, 0.00005)
        self.assertEqual(events[6].wait, 0.0)
        self.assertIsNone(events[1].wait)


class LevelTests(unittest.TestCase):
    def test_off_records_nothing(self):
        telemetry = Telemetry("off")
        for event in sample_events():
            telemetry.emit(event)
        self.assertFalse(telemetry.enabled)
        self.assertEqual(telemetry.counters()["events"], {})

    def test_debug_needs_a_path(self):
        with self.assertRaises(ValueError):
            Telemetry(Level.DEBUG)

    def test_benchmark_counts_without_writing(self):
        telemetry = Telemetry("benchmark")
        for event in sample_events():
            telemetry.emit(event)
        counters = telemetry.counters()
        self.assertEqual(counters["events"]["read"], 2)
        self.assertEqual(counters["events"]["transfer:load"], 1)
        self.assertEqual(counters["events"]["touch"], 1)
        self.assertEqual(counters["nbytes"]["read"], 6064)
        self.assertEqual(counters["last_step"], 1)
        self.assertEqual(counters["wait_histogram"], {"transfer:load:le6.4e-05": 1, "transfer:prefetch:le1e-06": 1})

    def test_debug_log_recomputes_the_benchmark_counters(self):
        """The cross-check of ARCHITECTURE section 5: a debug log replays to
        exactly the counters a benchmark run keeps."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            benchmark = Telemetry("benchmark")
            with Telemetry("debug", path=path, buffer_events=3) as debug:
                for event in sample_events() * 5:
                    benchmark.emit(event)
                    debug.emit(event)
                self.assertEqual(debug.counters(), benchmark.counters())
            events = list(read_events(path))
            self.assertEqual(events, sample_events() * 5)
            self.assertEqual(summarize(events), benchmark.counters())


if __name__ == "__main__":
    unittest.main()
