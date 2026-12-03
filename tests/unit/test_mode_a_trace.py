"""The anonymous workload preserves lengths, block identity, and the paired control."""

import json
from pathlib import Path
import tempfile
import unittest

from scripts.mode_a_trace import workload


class TraceInputs(unittest.TestCase):
    def test_deterministic_injective_blocks_and_private_first_block(self):
        rows = [
            dict(timestamp=i / 10, input_length=65, output_length=8, hash_ids=[90, 31, 90, 31, 4])
            for i in range(10)
        ]
        rows[-1]["hash_ids"] = [65537]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            data = workload(path)
            self.assertEqual(data, workload(path))
        self.assertEqual([r["row"] for r in data], list(range(10)))
        self.assertEqual(data[0]["shared"], data[1]["shared"])
        self.assertEqual(data[0]["shared"][:16], data[0]["shared"][32:48])
        self.assertNotEqual(data[0]["shared"][:16], data[0]["shared"][16:32])
        self.assertEqual(len({tuple(r["private"][:16]) for r in data}), len(data))
        for row in data:
            self.assertEqual(len(row["shared"]), 65)
            self.assertEqual(row["shared"][16:], row["private"][16:])
            self.assertEqual(row["output"], 8)
        self.assertEqual(data[-1]["padded_blocks"], 4)
