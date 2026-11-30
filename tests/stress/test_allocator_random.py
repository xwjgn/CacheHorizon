"""Random workloads against the unified allocator (DEVELOPMENT.md section 3.2).

Three in-memory tiers (GPU and CPU host-addressable, SSD opaque) with random
latency, injected I/O failures and cancellations that the backend may refuse.
After every operation:

* the allocator's checks hold: table invariants, every backend's allocated
  bytes equal what the table records for it, submitted operations match
  active transfers;
* every readable copy (READY, current data version) holds exactly the bytes
  the workload wrote, up to the tokens it claims, byte by byte;
* a refused operation (``LifecycleError``) or a ``None`` for lack of space
  changes neither the table nor any backend.

At the end every reference is dropped and everything drains to zero.
"""

from collections import Counter
import os
from pathlib import Path
import random
import tempfile
import unittest

from proj21_core.allocator import Allocator
from proj21_core.identity import Namespace, StaleHandleError
from proj21_core.lifecycle import LifecycleError, TransferKind, TransferState
from proj21_core.metadata import ReplicaState
from proj21_core.tiers import Owner, Tier
from proj21_storage.cpu_backend import CpuPoolBackend
from proj21_storage.memory import ManualClock, MemoryBackend
from proj21_storage.ssd_backend import SsdBackend
from proj21_storage.ssd_file import FaultPlan

from tests.support import Opaque, host_bytes

NS = Namespace("m", "rev", "tok", "bfloat16", "alloc-stress", 8)
BPT = 16
CAP = 8
BLOCK = CAP * BPT
WRITABLE = (Tier.GPU, Tier.CPU)
KEYS = [f"k{i}" for i in range(10)]
STEPS = int(os.environ.get("PROJ21_STRESS_STEPS", "1500"))


def memory_options(rng, clock):
    return dict(clock=clock, alignment=64,
                latency=lambda kind, n: rng.choice([0.0, 0.5, 1.0, 2.0]),
                fail=lambda kind, op, n: rng.random() < 0.08,
                can_cancel=lambda kind, op: rng.random() < 0.7)


def memory_backends(rng, clock, directory):
    """Every tier in memory, with random latency, failures and refused cancels."""
    options = memory_options(rng, clock)
    return {
        Tier.GPU: MemoryBackend(5 * BLOCK, tier=Tier.GPU, **options),
        Tier.CPU: MemoryBackend(10 * BLOCK, tier=Tier.CPU, **options),
        Tier.SSD: Opaque(MemoryBackend(24 * BLOCK, tier=Tier.SSD, **options)),
    }


def real_backends(rng, clock, directory):
    """The storage layer's CPU page pool and SSD extent file (with random EIO);
    the GPU tier stays in memory, standing in for HF's GPU slots."""
    return {
        Tier.GPU: MemoryBackend(5 * BLOCK, tier=Tier.GPU, **memory_options(rng, clock)),
        Tier.CPU: CpuPoolBackend.create(12 * BLOCK, clock=clock, backend="bytearray",
                                        slab_bytes=4 * BLOCK, class_sizes=[BLOCK, 2 * BLOCK]),
        Tier.SSD: SsdBackend.create(Path(directory) / "kv.bin", 24 * BLOCK, clock=clock,
                                    alignment=64, faults=FaultPlan(eio_rate=0.05, seed=rng.random())),
    }


class Workload:
    def __init__(self, seed, make_backends=memory_backends, directory=None):
        self.rng = random.Random(seed)
        self.clock = ManualClock()
        self.backends = make_backends(self.rng, self.clock, directory)
        self.alloc = Allocator(self.backends, clock=self.clock)
        ssd = self.backends[Tier.SSD]
        # Read SSD replicas past the fault plan, unbuffered so writes show at once.
        self.ssd_file = open(ssd.store.file.path, "rb", buffering=0) if hasattr(ssd, "store") else None
        self.held: Counter = Counter()
        self.content: dict = {}   # handle -> bytes the workload wrote, tokens [start, end)
        self.frames: dict = {}    # handle -> (rid, buffer) of a live vLLM-owned GPU copy
        self.leases: list = []
        self.pins: Counter = Counter()
        self.graveyard: list = []
        self.serial = 0
        self.refused = Counter()
        self.full = 0
        self.ended = Counter()
        self.reasons = Counter()
        self.kinds = Counter()

    # -- helpers
    def live(self):
        return list(self.alloc.table.handles())

    def pick(self, handles):
        return self.rng.choice(handles) if handles else None

    def held_blocks(self):
        return [h for h in sorted(self.held) if self.alloc.table.is_live(h)]

    def writable_tiers(self, handle):
        return sorted({r.tier for r in self.alloc.info(handle).current()
                       if not r.framework_owned and r.tier in WRITABLE})

    def readable_tiers(self, handle):
        info = self.alloc.info(handle)
        return sorted({r.tier for r in info.replicas if r.state is ReplicaState.READY
                       and r.version == info.version and not r.framework_owned})

    def fingerprint(self):
        table = self.alloc.table
        blocks = sorted((h, table.info(h)) for h in table.handles())
        usage = {tier: b.usage() for tier, b in self.backends.items()}
        return (blocks, sorted(table.transfers(), key=lambda t: t.tid),
                sorted(table.reclaimable(), key=lambda i: i.rid), len(table), usage)

    def take(self, handle):
        self.held[handle] += 1

    def drop(self, handle):
        self.held[handle] -= 1
        if not self.held[handle]:
            del self.held[handle]

    def record(self, transfers):
        for t in transfers:
            self.ended[t.state] += 1
            self.reasons[t.reason] += 1
            if t.state is TransferState.PUBLISHED:
                self.kinds[t.kind] += 1

    # -- operations; each returns normally or raises LifecycleError
    def op_alloc(self):
        tier = self.rng.choice(WRITABLE)
        handle = self.alloc.allocate(NS, tier=tier, capacity_tokens=CAP, bytes_per_token=BPT)
        if handle is None:
            self.full += 1
            return
        n = self.rng.randint(1, CAP)
        data = self.rng.randbytes(n * BPT)
        self.alloc.view(handle, tier=tier, token_start=0, token_end=n)[:] = data
        self.alloc.append(handle, n, tier=tier)
        self.take(handle)
        self.content[handle] = data

    def op_framework(self):
        """Mode A: a block whose data lives in a vLLM-owned GPU block."""
        handle = self.alloc.create_block(NS, capacity_tokens=CAP, bytes_per_token=BPT)
        self.serial += 1
        rid = self.alloc.observe_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                         location=("vllm", self.serial), allocated_bytes=BLOCK)
        n = self.rng.randint(1, CAP)
        data = self.rng.randbytes(n * BPT)
        buffer = bytearray(BLOCK)
        buffer[:len(data)] = data
        self.alloc.append(handle, n, tier=Tier.GPU)
        self.take(handle)
        self.content[handle] = data
        self.frames[handle] = (rid, buffer)

    def op_append(self):
        handle = self.pick(self.held_blocks())
        if handle is None or not self.writable_tiers(handle):
            return
        tier = self.rng.choice(self.writable_tiers(handle))
        info = self.alloc.info(handle)
        room = info.token_start + CAP - info.token_end
        if room == 0:
            return
        n = self.rng.randint(1, room)
        data = self.rng.randbytes(n * BPT)
        # Past token_end nobody reads, so writing before a refused append is harmless.
        self.alloc.view(handle, tier=tier, token_start=info.token_end,
                        token_end=info.token_end + n)[:] = data
        self.alloc.append(handle, n, tier=tier)
        self.content[handle] += data

    def op_modify(self):
        # Prefer changing a copy while another copy of the block is being read,
        # so that transfers of the old version really complete stale.
        busy = {}
        for t in self.alloc.table.transfers():
            if t.source_block in self.held and self.alloc.table.is_live(t.source_block):
                source_tier = next(r.tier for r in self.alloc.info(t.source_block).replicas
                                   if r.rid == t.source)
                others = [x for x in self.writable_tiers(t.source_block) if x != source_tier]
                if others:
                    busy[t.source_block] = others
        if busy and self.rng.random() < 0.7:
            handle = self.rng.choice(sorted(busy))
            tier = self.rng.choice(busy[handle])
        else:
            handle = self.pick(self.held_blocks())
            if handle is None or not self.writable_tiers(handle):
                return
            tier = self.rng.choice(self.writable_tiers(handle))
        self.alloc.modify(handle, tier=tier)  # announce first, then overwrite
        info = self.alloc.info(handle)
        data = self.rng.randbytes((info.token_end - info.token_start) * BPT)
        self.alloc.view(handle, tier=tier, token_start=info.token_start,
                        token_end=info.token_end)[:] = data
        self.content[handle] = data

    def op_seal(self):
        handle = self.pick(self.live())
        if handle is not None:
            self.alloc.seal(handle, self.rng.choice(KEYS))

    def op_lookup(self):
        handle = self.alloc.lookup(self.rng.choice(KEYS))
        if handle is not None:
            self.alloc.retain(handle)
            self.take(handle)

    def op_release(self):
        handle = self.pick(sorted(self.held))
        if handle is not None:
            self.alloc.release(handle)
            self.drop(handle)

    def op_migrate(self):
        handle = self.pick(self.live())
        if handle is None:
            return
        info = self.alloc.info(handle)
        free = [t for t in Tier if all(r.tier != t for r in info.replicas)]
        to = self.rng.choice(free) if free and self.rng.random() < 0.8 else self.rng.choice(list(Tier))
        kwargs = dict(to=to, move=self.rng.random() < 0.5)
        frame = self.frames.get(handle)
        if frame is not None and self.rng.random() < 0.7:
            kwargs.update(source=Tier.GPU, source_buffer=frame[1], move=False)
        elif self.rng.random() < 0.3:
            kwargs["source"] = self.rng.choice(list(Tier))
        if self.alloc.submit_migration(handle, **kwargs) is None:
            self.full += 1

    def op_writeback(self):
        lagging = []
        for handle in self.live():
            info = self.alloc.info(handle)
            lagging += [(handle, r.tier) for r in info.replicas if r.state is ReplicaState.READY
                        and r.version == info.version and r.token_end < info.token_end
                        and not r.framework_owned]
        if lagging and self.rng.random() < 0.8:
            handle, tier = self.rng.choice(sorted(lagging))
        else:
            handle, tier = self.pick(self.live()), self.rng.choice(list(Tier))
        if handle is not None:
            self.alloc.submit_writeback(handle, to=tier)

    def op_add_replica(self):
        handle = self.pick(self.live())
        if handle is not None and self.alloc.add_replica(handle, self.rng.choice(list(Tier))) is None:
            self.full += 1

    def op_cow(self):
        handle = self.pick(self.held_blocks())
        if handle is None:
            return
        result = self.alloc.cow(handle, tier=self.rng.choice(list(Tier)))
        if result is None:
            self.full += 1
            return
        new, _ = result
        self.drop(handle)
        self.take(new)
        self.content[new] = self.content[handle]

    def op_evict(self):
        handle = self.pick(self.live())
        if handle is not None and self.readable_tiers(handle):
            self.alloc.evict(handle, self.rng.choice(self.readable_tiers(handle)))

    def op_pin(self):
        handle = self.pick(self.held_blocks())
        if handle is not None and self.readable_tiers(handle):
            tier = self.rng.choice(self.readable_tiers(handle))
            self.alloc.pin(handle, tier)
            self.pins[(handle, tier)] += 1

    def op_unpin(self):
        key = self.pick(sorted(self.pins))
        if key is not None:
            self.alloc.unpin(*key)
            self.pins[key] -= 1
            if not self.pins[key]:
                del self.pins[key]

    def op_read(self):
        handle = self.pick(self.live())
        if handle is None or not self.readable_tiers(handle):
            return
        tier = self.rng.choice(self.readable_tiers(handle))
        info = self.alloc.info(handle)
        self.leases.append(self.alloc.acquire_read(
            handle, tier, upto=self.rng.randint(info.token_start, info.token_end)))

    def op_unread(self):
        if self.leases:
            self.alloc.release_read(self.leases.pop(self.rng.randrange(len(self.leases))))

    def op_cancel(self):
        transfer = self.pick(self.alloc.table.transfers())
        if transfer is not None:
            self.alloc.cancel_migration(transfer.tid)

    def op_poll(self):
        self.clock.advance(self.rng.choice([0.0, 0.25, 0.5, 1.0, 2.0]))
        self.record(self.alloc.poll_completions())

    def op_drop(self):
        """vLLM frees or reuses its block, preferably while core copies it."""
        frames = [h for h in sorted(self.frames) if self.alloc.table.is_live(h)]
        busy = [t.source_block for t in self.alloc.table.transfers() if t.source_block in self.frames]
        handle = self.pick(busy) if busy and self.rng.random() < 0.7 else self.pick(frames)
        if handle is None:
            return
        rid, buffer = self.frames.pop(handle)
        self.alloc.observe_dropped(handle, rid)
        buffer[:] = self.rng.randbytes(len(buffer))

    def op_race(self):
        """Change one copy while another copy of the same block is being read:
        the transfer of the old version must complete stale, never publish."""
        idle = {t.source_block for t in self.alloc.table.transfers()}
        candidates = [h for h in self.held_blocks() if h not in idle
                      and len(self.writable_tiers(h)) == 2 and not self.alloc.info(h).sealed
                      and self.alloc.info(h).refs == 1]
        if not candidates:
            return
        handle = self.rng.choice(candidates)
        read_from, change = self.rng.sample(WRITABLE, 2)
        if self.alloc.submit_migration(handle, to=Tier.SSD, source=read_from, move=False) is None:
            self.full += 1
            return
        try:
            self.alloc.modify(handle, tier=change)
        except LifecycleError:
            return  # e.g. pinned: the copy then publishes normally
        info = self.alloc.info(handle)
        data = self.rng.randbytes((info.token_end - info.token_start) * BPT)
        self.alloc.view(handle, tier=change, token_start=info.token_start,
                        token_end=info.token_end)[:] = data
        self.content[handle] = data

    def op_frame_race(self):
        """vLLM reuses its block while core is still copying it out."""
        frames = [h for h in sorted(self.frames) if self.alloc.table.is_live(h)]
        handle = self.pick(frames)
        if handle is None:
            return
        rid, buffer = self.frames[handle]
        info = self.alloc.info(handle)
        free = [t for t in (Tier.CPU, Tier.SSD) if all(r.tier != t for r in info.replicas)]
        if not free:
            return
        if self.alloc.submit_migration(handle, to=self.rng.choice(free), source=Tier.GPU,
                                       source_buffer=buffer, move=False) is None:
            self.full += 1
            return
        del self.frames[handle]
        self.alloc.observe_dropped(handle, rid)
        buffer[:] = self.rng.randbytes(len(buffer))

    def op_stale(self):
        handle = self.pick(self.graveyard)
        if handle is not None:
            try:
                self.alloc.retain(handle)
            except StaleHandleError:
                return
            raise AssertionError(f"stale {handle} was accepted")

    WEIGHTS = {
        "alloc": 8, "framework": 2, "append": 5, "modify": 3, "seal": 3, "lookup": 3,
        "release": 9, "migrate": 14, "writeback": 4, "add_replica": 3, "cow": 2, "evict": 6,
        "pin": 2, "unpin": 3, "read": 4, "unread": 4, "cancel": 2, "poll": 10, "drop": 2,
        "race": 2, "frame_race": 1, "stale": 1,
    }

    # -- checks
    def stored(self, tier, reservation, nbytes):
        if tier is Tier.SSD and self.ssd_file is not None:
            self.ssd_file.seek(reservation.location)
            return self.ssd_file.read(nbytes)
        return host_bytes(self.backends[tier], reservation, nbytes)

    def check(self):
        self.alloc.check_invariants()
        for backend in self.backends.values():
            inner = getattr(backend, "inner", None) or getattr(backend, "pool", None) \
                or getattr(backend, "store", None) or backend
            inner.check_invariants()
        for handle in self.live():
            info = self.alloc.info(handle)
            expected = self.content[handle]
            for r in info.replicas:
                if r.state is not ReplicaState.READY or r.version != info.version:
                    continue
                nbytes = (r.token_end - info.token_start) * BPT
                if r.framework_owned:
                    stored = bytes(self.frames[handle][1][:nbytes])
                else:
                    stored = self.stored(r.tier, r.location, nbytes)
                assert stored == expected[:nbytes], f"{handle} replica {r.rid} on {r.tier.name}: wrong data"

    def step(self):
        name = self.rng.choices(list(self.WEIGHTS), weights=list(self.WEIGHTS.values()))[0]
        before_live = set(self.live())
        before = self.fingerprint()
        try:
            getattr(self, "op_" + name)()
        except LifecycleError:
            self.refused[name] += 1
            assert self.fingerprint() == before, f"refused {name} changed the state"
        self.check()
        self.graveyard.extend(before_live - set(self.live()))

    def shutdown(self):
        """Drop every hold, finish every transfer and drain to empty tiers."""
        for lease in self.leases:
            self.alloc.release_read(lease)
        for (handle, tier), n in self.pins.items():
            for _ in range(n):
                self.alloc.unpin(handle, tier)
        for handle, n in self.held.items():
            for _ in range(n):
                self.alloc.release(handle)
        for transfer in self.alloc.table.transfers():
            self.alloc.cancel_migration(transfer.tid)
        self.clock.advance(100.0)
        self.record(self.alloc.poll_completions())
        assert self.alloc.table.transfers() == []
        for handle, (rid, _) in self.frames.items():
            if self.alloc.table.is_live(handle):
                self.alloc.observe_dropped(handle, rid)
        for handle in self.live():  # cached blocks: evict whatever remains
            while self.alloc.table.is_live(handle):
                info = self.alloc.info(handle)
                ready = [r for r in info.replicas
                         if r.state is ReplicaState.READY and not r.framework_owned]
                if not ready:
                    break
                self.alloc.evict(handle, ready[0].tier)
        self.check()
        if self.ssd_file is not None:
            self.ssd_file.close()
        for backend in self.backends.values():
            backend.close()


class RandomAllocator(unittest.TestCase):
    def test_real_cpu_and_ssd_backends(self):
        ended = Counter()
        for seed in range(2):
            with tempfile.TemporaryDirectory() as directory:
                work = Workload(seed, real_backends, directory)
                for _ in range(STEPS):
                    work.step()
                work.shutdown()
            self.assertEqual(len(work.alloc.table), 0, f"seed {seed}: blocks left")
            for tier, backend in work.backends.items():
                self.assertEqual(backend.usage().allocated_bytes, 0, f"seed {seed}: {tier.name} leaked")
            ended.update(work.ended)
        for state in (TransferState.PUBLISHED, TransferState.FAILED, TransferState.CANCELLED,
                      TransferState.DISCARDED):
            self.assertGreater(ended[state], 0, state)

    def test_random_workloads_keep_data_and_accounting_exact(self):
        ended, reasons, kinds, refused = Counter(), Counter(), Counter(), Counter()
        full = cancelled = cancel_refused = 0
        for seed in range(4):
            work = Workload(seed)
            for _ in range(STEPS):
                work.step()
            work.shutdown()
            self.assertEqual(len(work.alloc.table), 0, f"seed {seed}: blocks left")
            for tier, backend in work.backends.items():
                self.assertEqual(backend.usage().allocated_bytes, 0, f"seed {seed}: {tier.name} leaked")
                stats = getattr(backend, "inner", backend).stats()
                self.assertEqual(stats.in_flight, 0)
                cancelled += stats.cancelled
                cancel_refused += stats.cancel_refused
            ended.update(work.ended)
            reasons.update(work.reasons)
            kinds.update(work.kinds)
            refused.update(work.refused)
            full += work.full
        # The workloads really reach every outcome.
        for state in (TransferState.PUBLISHED, TransferState.FAILED, TransferState.CANCELLED,
                      TransferState.DISCARDED):
            self.assertGreater(ended[state], 0, state)
        for reason in ("source_dropped", "stale_version", "block_destroyed"):
            self.assertGreater(reasons[reason], 0, reason)
        for kind in TransferKind:
            self.assertGreater(kinds[kind], 0, kind)
        self.assertGreater(full, 0)
        self.assertGreater(cancelled, 0)
        self.assertGreater(cancel_refused, 0)
        self.assertGreater(sum(refused.values()), 0)


if __name__ == "__main__":
    unittest.main()
