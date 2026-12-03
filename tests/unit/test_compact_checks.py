"""Token comparisons in the device-side compact benchmark report."""

import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = (Path(__file__).resolve().parents[2] / "results" / "2026-12-02-b3-5060ti"
          / "tools" / "compact2.py")
checks = runpy.run_path(str(SCRIPT))["checks"]
HASH = "a" * 64
OTHER = "a" * 16 + "b" * 48


def row(method, *hashes, outcome="ok", **point):
    return {"point": dict(model="tiny", prompt=32, new=4, chunk=8, method=method, **point),
            "outcome": outcome, "runs": [{"tokens_sha256": value} for value in hashes]}


class ReferenceChecks(unittest.TestCase):
    def statuses(self, rows):
        return [line.split(": ", 1)[1].split()[0] for line in checks(rows)
                if line.startswith("tokens (")]

    def test_snapshot_without_git_is_unknown_and_separate_sweeps_stay_separate(self):
        manifest = runpy.run_path(str(SCRIPT.parents[3] / "scripts/b3_bench.py"))["manifest"]
        with tempfile.TemporaryDirectory() as empty:
            from unittest.mock import patch
            with patch.dict(manifest.__globals__, ROOT=Path(empty)):
                metadata = manifest(None)
        self.assertEqual(metadata["commit"], "unknown")
        self.assertIsNone(metadata["worktree_dirty"])
        # A historical JSON writer represented a missing Git checkout as clean.
        old = {"commit": "unknown", "worktree_dirty": False}
        rows = [dict(row("native", HASH), manifest=dict(old, time_utc="a")),
                dict(row("B3", HASH), manifest=dict(old, time_utc="b"))]
        self.assertCountEqual(self.statuses(rows), ["reference_only", "reference_missing"])

    def test_missing_native_with_one_variant_and_repeats(self):
        rows = [row("native", HASH, outcome="oom"), row("B3", HASH, HASH), row("B3", HASH)]
        self.assertEqual(self.statuses(rows), ["reference_missing"])

    def test_agreement_requires_distinct_configurations(self):
        rows = [row("B3", HASH, resident="first:1"), row("B3", HASH, resident="last:1")]
        self.assertEqual(self.statuses(rows), ["variants_agree"])
        self.assertEqual(self.statuses([row("B2", HASH), row("B3", OTHER)]), ["variants_disagree"])

    def test_reference_compares_full_hash_and_all_repeats(self):
        self.assertEqual(self.statuses([row("native", HASH), row("B3", HASH)]), ["reference_match"])
        self.assertEqual(self.statuses([row("native", HASH), row("B3", HASH, OTHER)]),
                         ["reference_mismatch"])
        self.assertEqual(self.statuses([row("native", HASH, OTHER), row("B3", HASH)]),
                         ["reference_conflict"])

    def test_no_comparisons_for_native_alone_or_failed_runs(self):
        self.assertEqual(self.statuses([row("native", HASH), row("B2", outcome="oom")]),
                         ["reference_only"])
        self.assertEqual(self.statuses([row("native", outcome="oom"), row("B2", outcome="oom")]),
                         ["reference_missing"])
        self.assertEqual(self.statuses([{"ladder": {"verified": 32}}]), [])

    def test_partial_native_hashes_preserve_known_mismatch_without_certifying_a_match(self):
        native = row("native", HASH, None)
        self.assertEqual(self.statuses([native, row("B3", OTHER)]), ["reference_mismatch"])
        self.assertEqual(self.statuses([native, row("B3", HASH)]), ["hash_unavailable"])
        self.assertEqual(self.statuses([native, row("B3", HASH, None)]), ["hash_unavailable"])

    def test_dirty_clean_and_unknown_worktrees_are_separate(self):
        for left, right in (({"worktree_dirty": True}, {"worktree_dirty": False}),
                            ({}, {"worktree_dirty": False}), ({}, {"worktree_dirty": True}),
                            ({"worktree_dirty": True, "time_utc": "a"}, {"worktree_dirty": True, "time_utc": "b"})):
            with self.subTest(left=left, right=right):
                native, variant = row("native", HASH), row("B3", HASH)
                native["manifest"] = {"commit": "base", **left}
                variant["manifest"] = {"commit": "base", **right}
                self.assertCountEqual(self.statuses([native, variant]), ["reference_only", "reference_missing"])

    def test_incompatible_comparison_conditions(self):
        for key, values in (("chunk", (8, 16)), ("seed", (0, 1)), ("dtype", ("bfloat16", "float32")),
                            ("sdpa_backend", ("math", "flash"))):
            with self.subTest(key=key):
                native, variant = row("native", HASH), row("B3", HASH)
                native["point"][key], variant["point"][key] = values
                self.assertCountEqual(self.statuses([native, variant]), ["reference_only", "reference_missing"])

    def test_prefix_only_archives_do_not_supply_a_full_reference_hash(self):
        native = row("native")
        native["runs"] = [{"tokens_sha256_prefix16": HASH[:16]}]
        self.assertEqual(self.statuses([native, row("B3", HASH)]), ["reference_missing"])

    def test_legacy_point_defaults_match_explicit_settings(self):
        native = row("native", HASH)
        variant = row("B3", HASH, seed=0, dtype="bfloat16", attn="sdpa", sdpa_backend="auto", device="cuda")
        self.assertEqual(self.statuses([native, variant]), ["reference_match"])

    def test_only_comparable_checkpoint_provenance_can_match(self):
        def checkpoint(method, model_rev, input_hash=HASH):
            sample = row(method, HASH, checkpoint="/models/" + model_rev, revision=model_rev)
            sample["provenance"] = dict(weights="checkpoint", model_revision=model_rev,
                                        tokenizer_revision=model_rev, input_ids_sha256=input_hash)
            return sample

        revision = "a" * 40
        native = checkpoint("native", revision)
        self.assertEqual(self.statuses([native, checkpoint("B3", revision)]), ["reference_match"])
        different = [checkpoint("B3", "b" * 40), checkpoint("B3", revision, OTHER), row("B3", HASH)]
        random = row("B3", HASH, checkpoint=None, revision=None)
        random["provenance"] = dict(weights="random", model_revision=None, tokenizer_revision=None,
                                    input_ids_sha256=HASH)
        different.append(random)
        for variant in different:
            with self.subTest(variant=variant):
                self.assertCountEqual(self.statuses([native, variant]), ["reference_only", "reference_missing"])
        for field in ("model_revision", "tokenizer_revision", "input_ids_sha256", "weights"):
            with self.subTest(missing=field):
                variant = checkpoint("B3", revision)
                del variant["provenance"][field]
                self.assertCountEqual(self.statuses([native, variant]),
                                      ["reference_only", "provenance_unverified"])
        variant = checkpoint("B3", revision)
        del variant["provenance"]
        self.assertCountEqual(self.statuses([row("native", HASH), variant]),
                              ["reference_only", "provenance_unverified"])

    def test_compact_expand_preserves_cross_file_reference_boundaries(self):
        native, variant = row("native", HASH), row("B3", HASH)
        native.update(env={"torch": "first"}, manifest={"commit": "before"})
        variant.update(env={"torch": "second"}, manifest={"commit": "after"})
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            inputs = [root / "native.jsonl", root / "variant.jsonl"]
            for path, sample in zip(inputs, (native, variant)):
                path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
            compact = subprocess.check_output([sys.executable, SCRIPT, *inputs], text=True)
            relay = root / "relay.txt"
            relay.write_text(compact, encoding="utf-8")
            expanded = root / "expanded.jsonl"
            subprocess.run([sys.executable, SCRIPT.with_name("expand2.py"), relay, expanded],
                           check=True, capture_output=True)
            rows = [json.loads(line) for line in expanded.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, [native, variant])
            self.assertCountEqual(self.statuses(rows), ["reference_only", "reference_missing"])
