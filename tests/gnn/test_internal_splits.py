"""T17.3 frozen internal split manifest invariants."""

import copy
import json
import tempfile
import unittest
from pathlib import Path

from src.gnn.splits import (
    SplitAuditError, build_external_split, build_internal_splits,
    intersect_internal_split_cache, load_internal_manifest, save_internal_manifest,
    validate_internal_manifest, count_distinct_internal_splits, _manifest_digest,
)


def row(i, smiles):
    return {"row_id": i, "smiles": smiles, "y": "must not be read"}


class InternalSplitTests(unittest.TestCase):
    def setUp(self):
        smiles = ["CCO", "OCC", "CCC", "CCCC", "CCCCC", "CCN", "CCCl",
                  "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "C1CCCCC1", "C1CCNCC1",
                  "C1CCOC1", "C1CCC1", "C1CCCC1", "C[C@H](O)F", "C[C@@H](O)F",
                  "[Na+].[Cl-]", "C#N", "CCF", "CCS", "CCP", "CC=O", "CCCO",
                  "NCCN", "OCCO", "CNC", "COC", "C1CCCCCC1", "C1CCCCC1O"]
        train = [row(i, s) for i, s in enumerate(smiles)]
        self.external = build_external_split(train, [row(100, "CCBr")])

    def test_seeded_group_split_coverage_and_scaffold_isolation(self):
        manifest = build_internal_splits(self.external)
        self.assertEqual(manifest["seeds"], [1, 2, 3, 4, 5])
        development = set(manifest["development_row_ids"])
        dev = {r["row_id"]: r for r in self.external["rows"]
               if r["partition"] == "development"}
        for seed in manifest["seeds"]:
            split = manifest["splits"][str(seed)]
            train = split["partitions"]["train"]
            validation = split["partitions"]["validation"]
            self.assertFalse(set(train) & set(validation))
            self.assertEqual(set(train) | set(validation), development)
            seen = {}
            for label, ids in (("train", train), ("validation", validation)):
                for i in ids:
                    group = dev[i]["group"]
                    self.assertIn(group, ("identity:" + dev[i]["identity"],
                                          "scaffold:" + dev[i]["scaffold"]))
                    self.assertEqual(seen.setdefault(group, label), label)
        self.assertEqual(len(manifest["manifest_digest_sha256"]), 64)

    def test_determinism_and_manifest_roundtrip(self):
        manifest = build_internal_splits(self.external)
        self.assertEqual(manifest, build_internal_splits(self.external))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "split.json"
            save_internal_manifest(manifest, path, self.external)
            self.assertEqual(load_internal_manifest(path, self.external), manifest)
            changed = copy.deepcopy(manifest)
            changed["splits"]["1"]["partitions"]["train"][0] += 1000
            changed["manifest_digest_sha256"] = _manifest_digest(changed)
            with self.assertRaises(SplitAuditError):
                save_internal_manifest(changed, path, self.external)
            changed = copy.deepcopy(manifest)
            changed["internal_algorithm"] = "different"
            changed["manifest_digest_sha256"] = _manifest_digest(changed)
            with self.assertRaises(SplitAuditError):
                validate_internal_manifest(changed, self.external)

    def test_digest_and_assignment_tampering_are_rejected(self):
        manifest = build_internal_splits(self.external)
        tampered = copy.deepcopy(manifest)
        tampered["splits"]["1"]["partitions"]["train"].pop()
        with self.assertRaises(SplitAuditError):
            validate_internal_manifest(tampered, self.external)
        tampered = copy.deepcopy(manifest)
        tampered["external_manifest_digest_sha256"] = "0" * 64
        with self.assertRaises(SplitAuditError):
            validate_internal_manifest(tampered, self.external)
        with self.assertRaises(SplitAuditError):
            validate_internal_manifest(manifest, {**self.external, "manifest_digest_sha256": "0" * 64})

    def test_cache_intersection_preserves_assignments_and_reports_exclusions(self):
        manifest = build_internal_splits(self.external)
        seed = 1
        original = manifest["splits"][str(seed)]["partitions"]
        all_ids = sorted(set(original["train"] + original["validation"]))
        cache = all_ids[::2]
        result = intersect_internal_split_cache(manifest, seed, cache, self.external)
        for partition, ids in original.items():
            self.assertEqual(result[partition]["assigned_row_ids"], ids)
            self.assertEqual(result[partition]["used_row_ids"], [i for i in ids if i in cache])
            self.assertEqual(result[partition]["excluded_row_ids"], [i for i in ids if i not in cache])
        self.assertEqual(intersect_internal_split_cache(manifest, seed, all_ids, self.external),
                         {p: {"assigned_row_ids": ids, "used_row_ids": ids,
                              "excluded_row_ids": []} for p, ids in original.items()})
        with self.assertRaises(SplitAuditError):
            intersect_internal_split_cache(manifest, 0, cache, self.external)

    def test_invalid_external_and_internal_manifests_fail_closed(self):
        with self.assertRaises(SplitAuditError):
            build_internal_splits({"manifest_version": 1})
        invalid = build_internal_splits(self.external)
        invalid["seeds"] = [1, 2, 3, 4]
        # Restore valid content digest to ensure semantic checks also reject it.
        from src.gnn.splits import _manifest_digest
        invalid["manifest_digest_sha256"] = _manifest_digest(invalid)
        with self.assertRaises(SplitAuditError):
            validate_internal_manifest(invalid, self.external)

        invalid = build_internal_splits(self.external)
        invalid["splits"]["1"]["partitions"]["extra"] = []
        invalid["manifest_digest_sha256"] = _manifest_digest(invalid)
        with self.assertRaises(SplitAuditError):
            validate_internal_manifest(invalid, self.external)

        invalid = build_internal_splits(self.external)
        train = invalid["splits"]["1"]["partitions"]["train"]
        train.append(train[0])
        invalid["splits"]["1"]["actual_rows"]["train"] += 1
        invalid["splits"]["1"]["row_deviation"]["train"] += 1
        invalid["manifest_digest_sha256"] = _manifest_digest(invalid)
        with self.assertRaises(SplitAuditError):
            validate_internal_manifest(invalid, self.external)

    def test_split_diversity_diagnostic_reports_unique_assignments(self):
        manifest = build_internal_splits(self.external)
        result = count_distinct_internal_splits(manifest, self.external)
        expected = len({tuple(manifest["splits"][str(seed)]["partitions"]["validation"])
                        for seed in range(1, 6)})
        self.assertEqual(result["distinct_split_count"], expected)
        self.assertEqual(result["seed_count"], 5)
        from unittest.mock import patch
        probe = copy.deepcopy(manifest)
        first = probe["splits"]["1"]["partitions"]["validation"]
        probe["splits"]["2"]["partitions"]["validation"] = list(reversed(first))
        with patch("src.gnn.splits.validate_internal_manifest", return_value=True):
            probed = count_distinct_internal_splits(probe, self.external)
        self.assertEqual(probed["distinct_split_count"], expected - 1)


if __name__ == "__main__":
    unittest.main()
