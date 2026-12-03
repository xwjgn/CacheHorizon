"""Direct gather planning, fit compatibility and replayable evaluation points."""
from dataclasses import replace
import unittest

from proj21_hf.planner import Calibration, calibrate, evaluation_points
from proj21_hf.residency import Geometry, gather_bytes
from tests.unit.test_planner import fake_rows, models


class SingleGatherPlanner(unittest.TestCase):
    def test_floor_and_calibration_roundtrip(self):
        legacy = Geometry(6, 4096, 256)
        direct = replace(legacy, single_gather=True)
        self.assertEqual(gather_bytes(direct, 65536, 32), (65536 + 31) * 4096)
        self.assertEqual(gather_bytes(legacy, 65536, 32), 2 * gather_bytes(direct, 65536, 32))
        workspace, compute, link = models()
        rows = fake_rows(direct, workspace, compute, link, weights=3 << 30)
        for row in rows:
            row["point"]["single_gather"] = True
        fit = calibrate(rows, link)
        self.assertTrue(Calibration.from_dict(fit.to_dict()).geometry.single_gather)
        points = evaluation_points(fit, 1024, 4, 5 << 30, chunk_sizes=[128, 512])
        self.assertTrue(any(p["method"] == "B3" for p in points))
        self.assertTrue(any(p["method"] == "native" for p in points))
        for point in points:
            self.assertEqual(point.get("single_gather", False), point["method"] == "B3")
        del rows[0]["point"]["single_gather"]
        with self.assertRaisesRegex(ValueError, "gather modes"):
            calibrate(rows, link)
        historic = fit.to_dict()
        del historic["geometry"]["single_gather"]
        self.assertFalse(Calibration.from_dict(historic).geometry.single_gather)

    def test_emitted_toml_uses_fit_mode_and_leaves_native_controls_runnable(self):
        import json
        from pathlib import Path
        import subprocess
        import sys
        import tempfile
        import tomllib
        from scripts.b3_bench import expand

        root = Path(__file__).resolve().parents[2]
        data = json.loads((root/"results/r4/b3_fit.json").read_text())
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            config, fit, target = (folder/v for v in ("input.toml", "fit.json", "plan.toml"))
            config.write_text("[defaults]\nsingle_gather = true\n")
            for enabled in (False, True):
                with self.subTest(direct=enabled):
                    data["geometry"]["single_gather"] = enabled
                    fit.write_text(json.dumps(data))
                    subprocess.run([sys.executable, str(root/"scripts/b3_bench.py"), "plan", "--fit", str(fit),
                                    "--budget-gib", "10", "--prompt", "16384", "--config", str(config),
                                    "--emit", str(target)], check=True, capture_output=True, text=True)
                    doc = tomllib.loads(target.read_text())
                    points = expand(doc["phases"]["evaluation"], doc["defaults"])
                    self.assertEqual({p["method"] for p in points}, {"B3", "native", "offloaded"})
                    for p in points:
                        self.assertEqual(p.get("single_gather", False), enabled and p["method"] == "B3")
