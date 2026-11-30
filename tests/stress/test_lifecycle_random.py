"""Random operation sequences against ``BlockTable`` (DEVELOPMENT.md section 3.2).

After every operation: all invariants hold (references and counters
nonnegative, byte totals conserved, transfers and leases match the replica
counters). Every refused operation leaves the table exactly as it was. Every
reservation handed to the table is freed exactly once, only after the table
lists it reclaimable, and never while it is framework-owned. At the end all
references are dropped and everything drains back to zero.
"""

from collections import Counter
import random
import unittest

from proj21_core.identity import Namespace, StaleHandleError
from proj21_core.lifecycle import BlockTable, LifecycleError, TransferState
from proj21_core.tiers import Owner, Reservation, Tier

NS = Namespace("m", "rev", "tok", "bfloat16", "stress", 8)
BPT = 2
CAP = 8
PLACES = [(Tier.GPU, Owner.HF_LAYER_SLOTS), (Tier.CPU, Owner.STORAGE_CPU_POOL),
          (Tier.CPU, Owner.STORAGE_MEMORY), (Tier.SSD, Owner.STORAGE_EXTENT)]
KEYS = [f"k{i}" for i in range(12)]


class Model:
    """The test's side: references it holds, leases, pins and owned space."""

    def __init__(self, seed: int):
        self.rng = random.Random(seed)
        self.table = BlockTable(clock=self.tick)
        self.now = 0.0
        self.held: Counter = Counter()
        self.leases: list = []
        self.pins: Counter = Counter()
        self.outstanding: set = set()   # reservations given to the table, not freed yet
        self.freed: set = set()
        self.serial = 0
        self.graveyard: list = []
        self.refused = Counter()
        self.done = Counter()
        self.reasons = Counter()

    def tick(self):
        self.now += 1.0
        return self.now

    # -- helpers
    def reservation(self, tokens=CAP):
        self.serial += 1
        extra = self.rng.choice([0, 0, BPT, 3])  # size-class or extent rounding
        res = Reservation(("loc", self.serial), tokens * BPT + extra, self.serial)
        self.outstanding.add(res)
        return res

    def give_back(self, res):
        """A reservation the table never took (the call was refused)."""
        self.outstanding.discard(res)

    def place(self, tokens=CAP):
        tier, owner = self.rng.choice(PLACES)
        return dict(tier=tier, owner=owner, reservation=self.reservation(tokens))

    def live_blocks(self):
        return list(self.table.handles())

    def pick_block(self):
        blocks = self.live_blocks()
        return self.rng.choice(blocks) if blocks else None

    def pick_replica(self, handle, pred=lambda r: True):
        replicas = [r for r in self.table.info(handle).replicas if pred(r)]
        return self.rng.choice(replicas).rid if replicas else None

    def fingerprint(self):
        blocks = sorted((h, self.table.info(h)) for h in self.table.handles())
        return (blocks, sorted(self.table.transfers(), key=lambda t: t.tid),
                sorted(self.table.reclaimable(), key=lambda i: i.rid), len(self.table))

    # -- operations; each returns normally or raises LifecycleError
    def op_create(self):
        handle = self.table.create(NS, capacity_tokens=CAP, bytes_per_token=BPT)
        self.held[handle] += 1
        rid = self.table.add_replica(handle, **self.place())
        self.table.append(handle, rid, self.rng.randint(1, CAP))

    def op_retain(self):
        handle = self.pick_block()
        if handle is not None:
            self.table.retain(handle)
            self.held[handle] += 1

    def op_lookup(self):
        handle = self.table.lookup(self.rng.choice(KEYS))
        if handle is not None:
            self.table.retain(handle)
            self.held[handle] += 1

    def op_release(self):
        if self.held:
            handle = self.rng.choice(sorted(self.held))
            self.table.release(handle)
            self.held[handle] -= 1
            if not self.held[handle]:
                del self.held[handle]

    def op_append(self):
        handle = self.pick_block()
        if handle is not None:
            rid = self.pick_replica(handle)
            if rid is not None:
                self.table.append(handle, rid, self.rng.randint(1, 3))

    def op_modify(self):
        busy = [t.block for t in self.table.transfers()]
        # Prefer blocks with transfers in flight so stale completions really occur.
        handle = self.rng.choice(busy) if busy and self.rng.random() < 0.6 else self.pick_block()
        if handle is not None:
            rid = self.pick_replica(handle)
            if rid is not None:
                self.table.modify(handle, rid)

    def op_seal(self):
        handle = self.pick_block()
        if handle is not None:
            self.table.seal(handle, self.rng.choice(KEYS))

    def op_copy(self):
        handle = self.pick_block()
        if handle is None:
            return
        rid = self.pick_replica(handle)
        if rid is None:
            return
        place = self.place()
        try:
            self.table.begin_copy(handle, rid, move=self.rng.random() < 0.5, **place)
        except LifecycleError:
            self.give_back(place["reservation"])
            raise

    def op_extend(self):
        handle = self.pick_block()
        if handle is not None:
            src, dst = self.pick_replica(handle), self.pick_replica(handle)
            if src is not None and dst is not None and src != dst:
                self.table.begin_extend(handle, src, dst)

    def op_add_empty(self):
        handle = self.pick_block()
        if handle is not None:
            place = self.place()
            try:
                self.table.add_replica(handle, **place)
            except LifecycleError:
                self.give_back(place["reservation"])
                raise

    def op_cow(self):
        held = [h for h in sorted(self.held) if self.table.is_live(h)]
        if not held:
            return
        handle = self.rng.choice(held)
        rid = self.pick_replica(handle)
        if rid is None:
            return
        place = self.place()
        try:
            new, _ = self.table.cow(handle, rid, **place)
        except LifecycleError:
            self.give_back(place["reservation"])
            raise
        self.held[handle] -= 1
        if not self.held[handle]:
            del self.held[handle]
        self.held[new] += 1

    def pick_transfer(self, states):
        transfers = [t for t in self.table.transfers() if t.state in states]
        return self.rng.choice(transfers) if transfers else None

    def op_submit(self):
        t = self.pick_transfer({TransferState.RESERVED})
        if t is not None:
            self.table.submitted(t.tid, op_id=t.tid)

    def op_complete(self):
        t = self.pick_transfer({TransferState.SUBMITTED, TransferState.CANCEL_REQUESTED})
        if t is not None:
            result = self.table.complete(t.tid, ok=self.rng.random() < 0.85,
                                         publish=self.rng.random() < 0.7)
            self.done[result.state] += 1
            self.reasons[result.reason] += 1

    def op_publish(self):
        t = self.pick_transfer({TransferState.COMPLETED})
        if t is not None:
            result = self.table.publish(t.tid)
            self.done[result.state] += 1
            self.reasons[result.reason] += 1

    def op_cancel(self):
        t = self.pick_transfer({TransferState.RESERVED, TransferState.SUBMITTED, TransferState.COMPLETED})
        if t is not None:
            self.table.cancel(t.tid)

    def op_read(self):
        handle = self.pick_block()
        if handle is not None:
            rid = self.pick_replica(handle)
            if rid is not None:
                info = self.table.info(handle)
                upto = self.rng.randint(info.token_start, info.token_end)
                self.leases.append(self.table.acquire_read(handle, rid, upto=upto))

    def op_unread(self):
        if self.leases:
            lease = self.leases.pop(self.rng.randrange(len(self.leases)))
            self.table.release_read(lease)

    def op_pin(self):
        handle = self.pick_block()
        if handle is not None:
            rid = self.pick_replica(handle)
            if rid is not None:
                self.table.pin(handle, rid)
                self.pins[(handle, rid)] += 1

    def op_unpin(self):
        if self.pins:
            key = self.rng.choice(sorted(self.pins))
            self.table.unpin(*key)
            self.pins[key] -= 1
            if not self.pins[key]:
                del self.pins[key]

    def op_retire(self):
        handle = self.pick_block()
        if handle is not None:
            rid = self.pick_replica(handle)
            if rid is not None:
                self.table.retire(handle, rid)

    def op_observe(self):
        handle = self.pick_block()
        if handle is not None:
            info = self.table.info(handle)
            self.table.observe_replica(handle, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                       location=("vllm", self.tick()), allocated_bytes=CAP * BPT,
                                       token_end=info.token_end)

    def op_drop(self):
        # Prefer framework copies that core transfers are reading right now.
        busy = [t.source_block for t in self.table.transfers()]
        handle = self.rng.choice(busy) if busy and self.rng.random() < 0.6 else self.pick_block()
        if handle is not None:
            rid = self.pick_replica(handle, lambda r: r.framework_owned)
            if rid is not None:
                self.table.observe_dropped(handle, rid)

    def op_reclaim(self):
        for item in self.table.reclaimable():
            assert not item.owner.framework_owned
            assert item.location in self.outstanding, "freeing space the table never took"
            self.outstanding.remove(item.location)
            self.freed.add(item.location)
            self.table.released(item.block, item.rid)

    def op_stale(self):
        if self.graveyard:
            handle = self.rng.choice(self.graveyard)
            try:
                self.table.retain(handle)
            except StaleHandleError:
                return
            raise AssertionError(f"stale {handle} was accepted")

    WEIGHTS = {
        "create": 8, "retain": 3, "lookup": 3, "release": 10, "append": 5, "modify": 4, "seal": 3,
        "copy": 6, "extend": 3, "add_empty": 2, "cow": 2, "submit": 6, "complete": 6, "publish": 2,
        "cancel": 2, "read": 4, "unread": 4, "pin": 2, "unpin": 3, "retire": 4, "observe": 2,
        "drop": 3, "reclaim": 4, "stale": 1,
    }

    def step(self):
        name = self.rng.choices(list(self.WEIGHTS), weights=list(self.WEIGHTS.values()))[0]
        before_live = set(self.table.handles())
        before = self.fingerprint()
        try:
            getattr(self, "op_" + name)()
        except LifecycleError:
            self.refused[name] += 1
            assert self.fingerprint() == before, f"refused {name} changed the table"
        self.table.check_invariants()
        self.graveyard.extend(before_live - set(self.table.handles()))

    def shutdown(self):
        """Drop every hold, finish every transfer and drain to an empty table."""
        for lease in self.leases:
            self.table.release_read(lease)
        for (handle, rid), n in self.pins.items():
            for _ in range(n):
                self.table.unpin(handle, rid)
        for handle, n in self.held.items():
            for _ in range(n):
                self.table.release(handle)
        for t in self.table.transfers():
            if t.state is TransferState.RESERVED:
                self.table.cancel(t.tid)
            elif t.state is TransferState.COMPLETED:
                self.table.publish(t.tid)
            else:
                self.table.complete(t.tid)
        for handle in list(self.table.handles()):
            for r in self.table.info(handle).replicas:
                if r.framework_owned:
                    self.table.observe_dropped(handle, r.rid)
        for handle in list(self.table.handles()):  # cached blocks: evict what remains
            if self.table.is_live(handle):
                for r in self.table.info(handle).current():
                    self.table.retire(handle, r.rid)
        self.op_reclaim()
        self.table.check_invariants()


class RandomLifecycle(unittest.TestCase):
    def run_seed(self, seed, steps):
        model = Model(seed)
        for _ in range(steps):
            model.step()
        model.shutdown()
        self.assertEqual(len(model.table), 0, f"seed {seed}: blocks left after shutdown")
        self.assertEqual(model.outstanding, set(), f"seed {seed}: space never freed")
        self.assertEqual(sum(a.allocated_bytes for a in model.table.usage().values()), 0)
        self.assertEqual(model.table.transfers(), [])
        return model

    def test_random_sequences_keep_invariants(self):
        totals = Counter()
        reasons = Counter()
        for seed in range(5):
            model = self.run_seed(seed, 1200)
            totals.update(model.done)
            reasons.update(model.reasons)
        # Some completions arrive after the framework reused the source they read.
        self.assertGreater(reasons["source_dropped"], 0)
        # The sequences really exercise every way a transfer can end.
        for state in (TransferState.PUBLISHED, TransferState.FAILED, TransferState.CANCELLED,
                      TransferState.DISCARDED):
            self.assertGreater(totals[state], 0, state)


if __name__ == "__main__":
    unittest.main()
