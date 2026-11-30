import errno
import os
from pathlib import Path
import tempfile
import unittest

from proj21_storage.errors import ShortIOError, StaleAllocationError
from proj21_storage.ssd_file import FaultPlan, SsdExtentStore, SsdFile

KIB = 1024
HAS_POSITIONAL = hasattr(os, "pread") and hasattr(os, "pwrite")


class TempDir(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._dir.cleanup)
        self.dir = Path(self._dir.name)

    def open(self, name="kv.bin", capacity=64 * KIB, **kwargs):
        ssd = SsdFile(self.dir / name, capacity, **kwargs)
        self.addCleanup(ssd.close)
        return ssd


class FileLifecycle(TempDir):
    def test_preallocates_to_capacity(self):
        ssd = self.open()
        self.assertEqual((self.dir / "kv.bin").stat().st_size, 64 * KIB)
        self.assertEqual(ssd.read_at(0, 16), bytes(16))

    def test_refuses_an_existing_path_unless_asked(self):
        (self.dir / "kv.bin").write_bytes(b"precious")
        with self.assertRaises(FileExistsError):
            SsdFile(self.dir / "kv.bin", 64 * KIB)
        self.assertEqual((self.dir / "kv.bin").read_bytes(), b"precious")
        ssd = self.open(exist_ok=True)
        self.assertEqual(ssd.read_at(0, 8), b"precious")
        self.assertEqual((self.dir / "kv.bin").stat().st_size, 64 * KIB)

    def test_delete_on_close_and_idempotent_close(self):
        ssd = SsdFile(self.dir / "tmp.bin", 4 * KIB, delete_on_close=True)
        ssd.close()
        ssd.close()
        self.assertFalse((self.dir / "tmp.bin").exists())
        with self.assertRaises(ValueError):
            ssd.read_at(0, 1)


class PositionedIO(TempDir):
    paths = [False] + ([True] if HAS_POSITIONAL else [])

    def test_round_trip_on_every_available_path(self):
        payload = bytes(range(256)) * 20
        for positional in self.paths:
            with self.subTest(positional=positional):
                ssd = self.open(f"rt-{positional}.bin", positional=positional)
                ssd.write_at(1000, payload)
                self.assertEqual(ssd.read_at(1000, len(payload)), payload)
                buffer = bytearray(10)
                ssd.readinto_at(1005, buffer)
                self.assertEqual(bytes(buffer), payload[5:15])
                ssd.sync()

    def test_out_of_range_io_is_rejected(self):
        ssd = self.open(capacity=4 * KIB)
        with self.assertRaises(ValueError):
            ssd.write_at(4 * KIB - 1, b"ab")
        with self.assertRaises(ValueError):
            ssd.read_at(-1, 1)
        with self.assertRaises(TypeError):
            ssd.readinto_at(0, b"readonly")

    def test_concurrent_writers_do_not_interfere(self):
        import threading

        for positional in self.paths:
            with self.subTest(positional=positional):
                ssd = self.open(f"mt-{positional}.bin", positional=positional)

                def fill(index):
                    for _ in range(20):
                        ssd.write_at(index * 4 * KIB, bytes([index]) * 4 * KIB)

                threads = [threading.Thread(target=fill, args=(i,)) for i in range(8)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                for index in range(8):
                    expected = bytes([index]) * 4 * KIB
                    self.assertEqual(ssd.read_at(index * 4 * KIB, 4 * KIB), expected)


class FaultInjection(TempDir):
    paths = PositionedIO.paths

    def test_short_transfers_are_completed_by_retrying(self):
        payload = os.urandom(10_000)
        for positional in self.paths:
            with self.subTest(positional=positional):
                ssd = self.open(f"short-{positional}.bin", positional=positional,
                                faults=FaultPlan(max_io_bytes=777))
                ssd.write_at(3, payload)
                self.assertEqual(ssd.read_at(3, len(payload)), payload)
                stats = ssd.stats()
                self.assertEqual(stats.write_calls, 13)
                self.assertEqual(stats.short_writes, 12)
                self.assertEqual(stats.short_reads, 12)
                self.assertEqual((stats.bytes_written, stats.bytes_read), (10_000, 10_000))

    def test_io_error_propagates(self):
        ssd = self.open(faults=FaultPlan(eio_calls=frozenset({2})))
        ssd.write_at(0, b"first")
        with self.assertRaises(OSError) as caught:
            ssd.write_at(0, b"second")
        self.assertEqual(caught.exception.errno, errno.EIO)
        self.assertEqual(ssd.stats().errors, 1)
        self.assertEqual(ssd.read_at(0, 5), b"first")

    def test_premature_end_of_file(self):
        ssd = self.open(faults=FaultPlan(max_io_bytes=4, eof_calls=frozenset({3})))
        ssd.write_at(0, b"abcd")  # call 1
        with self.assertRaises(ShortIOError) as caught:
            ssd.read_at(0, 8)  # call 2 reads 4 bytes, call 3 hits EOF
        self.assertIsInstance(caught.exception, OSError)
        self.assertEqual(ssd.stats().bytes_read, 4)

    def test_disk_full_mid_write(self):
        ssd = self.open(faults=FaultPlan(enospc_after_bytes=6 * KIB))
        ssd.write_at(0, b"a" * 4 * KIB)
        with self.assertRaises(OSError) as caught:
            ssd.write_at(4 * KIB, b"b" * 4 * KIB)
        self.assertEqual(caught.exception.errno, errno.ENOSPC)
        self.assertEqual(ssd.stats().bytes_written, 6 * KIB)  # the partial write is counted

    def test_random_errors_are_reproducible(self):
        def failures(seed):
            ssd = self.open(f"rand-{seed}-{len(self._outcomes)}.bin",
                            faults=FaultPlan(eio_rate=0.3, seed=seed))
            result = []
            for index in range(30):
                try:
                    ssd.write_at(0, b"x")
                    result.append(False)
                except OSError:
                    result.append(True)
            self._outcomes.append(result)
            return result

        self._outcomes = []
        self.assertEqual(failures(7), failures(7))
        self.assertTrue(any(self._outcomes[0]))

    def test_invalid_plans_are_rejected(self):
        with self.assertRaises(ValueError):
            FaultPlan(max_io_bytes=0)
        with self.assertRaises(ValueError):
            FaultPlan(eio_rate=2)


class ExtentStore(TempDir):
    def store(self, **kwargs):
        store = SsdExtentStore(self.dir / "store.bin", 64 * KIB, alignment=4 * KIB, **kwargs)
        self.addCleanup(store.close)
        return store

    def test_extents_hold_independent_payloads(self):
        store = self.store()
        extents = [store.allocate(5000) for _ in range(4)]
        for index, extent in enumerate(extents):
            store.write(extent, bytes([index + 1]) * 5000)
        for index, extent in enumerate(extents):
            self.assertEqual(store.read(extent), bytes([index + 1]) * 5000)
        store.check_invariants()

    def test_io_is_bounded_by_the_payload(self):
        store = self.store()
        extent = store.allocate(5000)
        with self.assertRaises(ValueError):
            store.write(extent, b"x" * 5001)
        with self.assertRaises(ValueError):
            store.read(extent, 4999, 2)

    def test_freed_extent_cannot_be_used(self):
        store = self.store()
        extent = store.allocate(4 * KIB)
        store.free(extent)
        with self.assertRaises(StaleAllocationError):
            store.write(extent, b"x")
        with self.assertRaises(StaleAllocationError):
            store.read(extent)

    def test_failed_write_keeps_the_extent_for_the_caller_to_free(self):
        store = self.store(faults=FaultPlan(eio_calls=frozenset({1})))
        extent = store.allocate(4 * KIB)
        with self.assertRaises(OSError):
            store.write(extent, b"x" * 4 * KIB)
        self.assertTrue(store.allocator.is_live(extent))
        store.free(extent)
        self.assertEqual(store.allocator.stats().free_bytes, 64 * KIB)

    def test_scattered_extents_round_trip(self):
        store = self.store()
        hold = [store.allocate(4 * KIB) for _ in range(16)]
        for index in (1, 3, 4, 9):
            store.free(hold[index])
        pieces = store.allocate_scattered(14 * KIB, max_pieces=3)
        payload = os.urandom(14 * KIB)
        cursor = 0
        for piece in pieces:
            store.write(piece, payload[cursor : cursor + piece.requested])
            cursor += piece.requested
        self.assertEqual(b"".join(store.read(p) for p in pieces), payload)


if __name__ == "__main__":
    unittest.main()
