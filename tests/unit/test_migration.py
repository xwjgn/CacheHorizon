"""Heat -> plan -> migrations through the unified allocator (migration.MigrationDriver).

The generic path (mode A's SSD tier, replays): blocks keyed by prefix keys,
heat from a ``HotnessMonitor``, a three-tier plan, and the moves carried out
by the allocator over the storage layer's real CPU page pool and SSD file.
"""

from pathlib import Path
import tempfile
import unittest

from proj21_core.allocator import Allocator
from proj21_core.hotness import HotnessMonitor
from proj21_core.identity import Namespace
from proj21_core.migration import MigrationDriver
from proj21_core.placement import TierBudget, TieringPolicy, Unit
from proj21_core.telemetry import Kind, Telemetry
from proj21_core.tiers import Tier
from proj21_storage.cpu_backend import CpuPoolBackend
from proj21_storage.memory import ManualClock, MemoryBackend
from proj21_storage.ssd_backend import SsdBackend

NS = Namespace("m", "rev", "tok", "bfloat16", "migration-test", 16)
BPT = 64
BLOCK = BPT * 16  # 1 KiB


class Driver(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.clock = ManualClock()
        self.gpu = MemoryBackend(2 * BLOCK, tier=Tier.GPU, clock=self.clock)
        self.cpu = CpuPoolBackend.create(8 * BLOCK, clock=self.clock, backend="bytearray",
                                         slab_bytes=4 * BLOCK, min_class=BLOCK)
        self.ssd = SsdBackend.create(Path(directory.name) / "kv.bin", 32 * BLOCK, clock=self.clock,
                                     alignment=BLOCK)
        self.addCleanup(self.ssd.close)
        self.alloc = Allocator({Tier.GPU: self.gpu, Tier.CPU: self.cpu, Tier.SSD: self.ssd}, clock=self.clock)
        self.telemetry = Telemetry("benchmark")
        self.monitor = HotnessMonitor(4.0, telemetry=self.telemetry)
        self.handles = {}
        for i in range(6):  # six full blocks, all on the CPU
            handle = self.alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=16, bytes_per_token=BPT)
            view = self.alloc.view(handle, tier=Tier.CPU)
            view[:] = bytes([i + 1]) * BLOCK
            self.alloc.append(handle, 16, tier=Tier.CPU)
            self.handles[f"k{i}"] = handle

    def units(self):
        units = []
        for key, handle in self.handles.items():
            tier = min(r.tier for r in self.alloc.info(handle).current())
            units.append(Unit(key, BLOCK, tier, self.monitor.heat(key).rate))
        return units

    def plan(self, gpu=1, cpu=3, ssd=32):
        return TieringPolicy().plan(self.units(), [TierBudget(Tier.GPU, gpu * BLOCK, 0.0),
                                                   TierBudget(Tier.CPU, cpu * BLOCK, 1e-10),
                                                   TierBudget(Tier.SSD, ssd * BLOCK, 1e-9)])

    def test_heat_drives_hot_warm_cold(self):
        # k0 every step, k1 every other step, k2 twice, k3..k5 once at the start
        for step in range(12):
            self.monitor.advance(1 if step else 0)
            self.monitor.access("k0")
            if step % 2 == 0:
                self.monitor.access("k1")
            if step in (5, 11):
                self.monitor.access("k2")
            if step == 0:
                for key in ("k3", "k4", "k5"):
                    self.monitor.access(key)
        plan = self.plan()
        self.assertEqual(plan.assignment["k0"], Tier.GPU)
        self.assertEqual({k for k, t in plan.assignment.items() if t == Tier.CPU}, {"k1", "k2", "k3"})
        self.assertEqual({k for k, t in plan.assignment.items() if t == Tier.SSD}, {"k4", "k5"})
        driver = MigrationDriver(self.alloc, telemetry=self.telemetry, step=lambda: self.monitor.step)
        applied = driver.apply(plan, self.handles)
        self.assertEqual(len(applied.started), 3)
        self.assertEqual(applied.skipped, [])
        self.alloc.poll_completions()
        self.alloc.check_invariants()
        for key, tier in plan.assignment.items():
            info = self.alloc.info(self.handles[key])
            self.assertEqual([r.tier for r in info.current()], [tier], key)
            # the data moved with the block
            raw = bytes(self.alloc.view(self.handles[key], tier=tier)) if tier != Tier.SSD else None
            if raw is not None:
                self.assertEqual(raw, bytes([int(key[1]) + 1]) * BLOCK)
        events = self.telemetry.counters()["events"]
        self.assertEqual(events["decision:plan"], 1)
        self.assertEqual(events["decision:demote"] + events.get("decision:promote", 0), 3)

        # a cold block comes back when it heats up; the cooled k3 makes room
        for _ in range(4):
            self.monitor.advance()
            self.monitor.access("k5")
            self.monitor.access("k0")
        plan = self.plan()
        self.assertEqual(plan.assignment["k5"], Tier.CPU)
        applied = driver.apply(plan, self.handles)
        self.assertEqual(applied.skipped, [])
        self.alloc.poll_completions()
        self.alloc.check_invariants()
        self.assertEqual([r.tier for r in self.alloc.info(self.handles["k5"]).current()], [Tier.CPU])
        self.assertEqual(bytes(self.alloc.view(self.handles["k5"], tier=Tier.CPU)), bytes([6]) * BLOCK)

    def test_refused_moves_are_skipped_with_a_reason(self):
        self.monitor.access("k0")
        plan = self.plan(gpu=0, cpu=1)
        pinned = self.handles["k1"]
        self.alloc.pin(pinned, Tier.CPU)
        handles = dict(self.handles)
        del handles["k2"]
        driver = MigrationDriver(self.alloc)
        applied = driver.apply(plan, handles)
        reasons = {move.key: reason for move, reason in applied.skipped}
        self.assertIn("pinned", reasons["k1"])
        self.assertEqual(reasons["k2"], "no handle for this unit")
        self.assertTrue(all(move.dst == Tier.SSD for move, _ in applied.started))
        self.alloc.poll_completions()
        self.alloc.check_invariants()
        self.alloc.unpin(pinned, Tier.CPU)

    def test_no_room_is_a_skip(self):
        small = SsdBackend.create(Path(tempfile.mkdtemp()) / "tiny.bin", BLOCK, clock=self.clock, alignment=BLOCK,
                                  delete_on_close=True)
        self.addCleanup(small.close)
        alloc = Allocator({Tier.CPU: CpuPoolBackend.create(8 * BLOCK, clock=self.clock, backend="bytearray",
                                                           slab_bytes=4 * BLOCK, min_class=BLOCK),
                           Tier.SSD: small}, clock=self.clock)
        handles = {}
        for key in ("a", "b"):
            handle = alloc.allocate(NS, tier=Tier.CPU, capacity_tokens=16, bytes_per_token=BPT)
            alloc.append(handle, 16, tier=Tier.CPU)
            handles[key] = handle
        units = [Unit(key, BLOCK, Tier.CPU, 0.0) for key in handles]
        plan = TieringPolicy().plan(units, [TierBudget(Tier.CPU, 0, 1.0), TierBudget(Tier.SSD, 4 * BLOCK, 2.0)])
        applied = MigrationDriver(alloc).apply(plan, handles)
        self.assertEqual(len(applied.started), 1)
        self.assertEqual([reason for _, reason in applied.skipped], ["no room in SSD"])
        alloc.poll_completions()
        alloc.check_invariants()

    def test_touch_does_not_keep_a_block_hot(self):
        """GPU-retention refreshes (vLLM touch) must not heat what they refresh."""
        for step in range(8):
            self.monitor.advance(1 if step else 0)
            self.monitor.touch("k0")
            self.monitor.access("k1")
        self.assertEqual(self.monitor.heat("k0").rate, 0.0)
        plan = self.plan(gpu=1)
        self.assertEqual(plan.assignment["k1"], Tier.GPU)
        self.assertNotEqual(plan.assignment["k0"], Tier.GPU)
        self.assertEqual(self.telemetry.counters()["events"]["touch"], 8)
        self.assertEqual(self.telemetry.counters()["events"][Kind.READ.value], 8)  # k1 only


if __name__ == "__main__":
    unittest.main()
