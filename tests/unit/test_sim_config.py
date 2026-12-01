"""The P1 simulation configurations and the run script's grid expansion."""

import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

from proj21_core.scheduling import make_scheduler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import run_sim  # noqa: E402

SHARED = ("placement", "segments", "slo", "hardware", "working_points")


def load(name):
    return tomllib.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


class Configs(unittest.TestCase):
    def test_round_two_keeps_round_one_conditions(self):
        r1, r2, posthoc = load("sim_p1.toml"), load("sim_p1_r2.toml"), load("sim_p1_r2_posthoc.toml")
        for section in SHARED:
            self.assertEqual(r1[section], r2[section], section)
            self.assertEqual(r1[section], posthoc[section], section)
        self.assertEqual(r2["gate"]["method"], "deadline_bw")
        self.assertNotIn("gate", r1)  # round 1 defaults to deadline

    def test_every_configuration_builds(self):
        for name in ("sim_p1.toml", "sim_p1_r2.toml", "sim_p1_r2_posthoc.toml"):
            config = load(name)
            for mode in ("tune", "test"):
                if mode not in config:
                    continue
                entries = run_sim.expand_grid(config[mode]["schedulers"])
                labels = [e.get("label", e["name"]) for e in entries]
                self.assertEqual(len(labels), len(set(labels)), f"{name} {mode}: labels must be unique")
                for entry in entries:
                    make_scheduler(entry["name"], **entry.get("params", {}))

    def test_grid_is_a_cartesian_product(self):
        entries = run_sim.expand_grid([{"name": "fixed_window", "params": {"writes": "share:0.5"},
                                        "grid": {"window": [4, 256], "writes": ["share:0.25"]}}])
        self.assertEqual([e["label"] for e in entries],
                         ["fixed_window[window=4,writes=share:0.25]", "fixed_window[window=256,writes=share:0.25]"])
        self.assertEqual(entries[1]["params"], {"writes": "share:0.25", "window": 256})
        single = run_sim.expand_grid([{"name": "fixed_window", "grid": {"window": [4]}}])
        self.assertEqual(single[0]["label"], "fixed_window[window=4]")  # round-1 labels
        # A label (e.g. an ablation: or bound: prefix) is kept in front of the grid values.
        ablation = run_sim.expand_grid([{"name": "deadline_bw", "label": "ablation:guard",
                                         "grid": {"write_guard": [0.5, 1.0]}}])
        self.assertEqual([e["label"] for e in ablation],
                         ["ablation:guard[write_guard=0.5]", "ablation:guard[write_guard=1.0]"])

    def test_manifest_names_configs_outside_the_repository(self):
        self.assertEqual(run_sim.repo_path(run_sim.ROOT / "configs" / "sim_p1.toml"), "configs/sim_p1.toml")
        outside = Path(tempfile.gettempdir()).resolve() / "my.toml"
        self.assertEqual(run_sim.repo_path(outside), str(outside))


if __name__ == "__main__":
    unittest.main()
