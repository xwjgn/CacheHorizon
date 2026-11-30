import dataclasses
import unittest

from proj21_core.identity import BlockHandle, Namespace
from proj21_core.metadata import BlockMeta, InvariantError, Replica, ReplicaState
from proj21_core.tiers import Owner, Reservation, Tier

NS = Namespace("m", "rev", "tok", "bfloat16", "layout", 16)
S = ReplicaState


def block(**overrides):
    fields = dict(handle=BlockHandle(0, 0, NS.key), namespace=NS, capacity_tokens=16,
                  bytes_per_token=4, token_start=0, token_end=16)
    fields.update(overrides)
    return BlockMeta(**fields)


def replica(rid=1, tier=Tier.CPU, owner=Owner.STORAGE_CPU_POOL, nbytes=64, state=S.READY,
            version=0, token_end=16, **extra):
    return Replica(rid, tier, owner, Reservation(rid, nbytes, rid), nbytes, state, version,
                   token_end, **extra)


class BlockMetadata(unittest.TestCase):
    def test_bytes_and_replica_classification(self):
        meta = block(token_end=12, version=1)
        current = replica(1, version=1, token_end=12)
        lagging = replica(2, tier=Tier.SSD, owner=Owner.STORAGE_EXTENT, version=1, token_end=8)
        stale = replica(3, tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL, version=0, token_end=12)
        meta.replicas = {1: current, 2: lagging, 3: stale}
        meta.check()
        self.assertEqual(meta.valid_tokens, 12)
        self.assertEqual(meta.valid_bytes, 48)
        self.assertEqual(meta.allocated_bytes, 192)
        self.assertEqual(list(meta.current_replicas()), [current])
        self.assertEqual(list(meta.current_replicas(Tier.SSD)), [])
        info = meta.snapshot()
        self.assertEqual(info.current(), (current.snapshot(),))
        self.assertEqual(info.valid_bytes, 48)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            info.refs = 5  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            info.replicas[0].pins = 1  # type: ignore[misc]

    def test_check_rejects_corrupt_records(self):
        cases = {
            "negative refs": block(refs=-1),
            "beyond capacity": block(token_end=17),
            "sealed without key": block(sealed=True),
            "indexed unsealed": block(indexed=True),
            "wrong namespace": block(handle=BlockHandle(0, 0, "ns1:other")),
            "wrong tier": block(replicas={1: replica(tier=Tier.SSD)}),
            "too small": block(replicas={1: replica(nbytes=60)}),
            "future version": block(replicas={1: replica(version=1)}),
            "beyond block end": block(token_end=8, replicas={1: replica(token_end=16)}),
            "pinned framework": block(replicas={1: replica(tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL, pins=1)}),
            "pinned unreferenced": block(refs=0, replicas={1: replica(pins=1)}),
            "pinned in flight": block(replicas={1: replica(state=S.INFLIGHT, pins=1)}),
            "reader on reserved": block(replicas={1: replica(state=S.RESERVED, readers=1)}),
            "reclaimable in use": block(replicas={1: replica(state=S.RECLAIMABLE, inflight=1)}),
            "framework retiring": block(replicas={1: replica(tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL,
                                                             state=S.RETIRING)}),
            "stale managed ready": block(version=1, replicas={1: replica(version=0)}),
            "misfiled": block(replicas={2: replica(rid=1)}),
            "negative counter": block(replicas={1: replica(readers=-1)}),
        }
        for name, meta in cases.items():
            with self.subTest(name), self.assertRaises(InvariantError):
                meta.check()

    def test_framework_replica_may_be_stale_until_dropped(self):
        meta = block(version=1, replicas={1: replica(tier=Tier.GPU, owner=Owner.VLLM_BLOCK_POOL, version=0)})
        meta.check()
        self.assertFalse(meta.has_current())


if __name__ == "__main__":
    unittest.main()
