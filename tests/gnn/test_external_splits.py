"""T17.2 external split invariants using real RDKit molecules."""

import unittest
import copy
import tempfile
from pathlib import Path
from src.gnn.splits import (SplitAuditError, build_external_split, load_external_manifest, save_external_manifest, validate_external_manifest, _manifest_digest)


class ProtectedRow(dict):
    def __getitem__(self, key):
        if key not in ("row_id", "smiles"):
            raise AssertionError(f"Unexpected field access: {key}")
        return super().__getitem__(key)


def row(index, smiles):
    return ProtectedRow(row_id=index, smiles=smiles, y=object())


class ExternalSplitTests(unittest.TestCase):
    def setUp(self):
        self.train = [row(i, smiles) for i, smiles in enumerate([
            "CCO", "OCC", "CCC", "CCCC", "CCCCC", "CCCCCC", "CCN", "CCCl",
            "c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "C1CCCCC1",
            "C1CCNCC1", "C1CCOC1", "C1CCC1", "C1CCCC1",
            "C[C@H](O)F", "C[C@@H](O)F", "[Na+].[Cl-]", "C#N",
        ])]
        self.test = [row(100, "CCBr"), row(101, "C1COCCN1")]

    def test_partition_coverage_groups_duplicates_and_provenance(self):
        result = build_external_split(self.train, self.test)
        partitions = result["partitions"]
        self.assertEqual(set().union(*(set(v) for v in partitions.values())),
                         {r["row_id"] for r in self.train + self.test})
        self.assertEqual(sum(map(len, partitions.values())), len(self.train) + len(self.test))
        self.assertTrue(all(partitions[k] for k in partitions))
        self.assertEqual(partitions["test"], [100, 101])
        rows = {r["row_id"]: r for r in result["rows"]}
        self.assertEqual(rows[0]["identity"], rows[1]["identity"])
        self.assertEqual(rows[0]["partition"], rows[1]["partition"])
        self.assertEqual(rows[8]["group"], rows[9]["group"])
        self.assertEqual(rows[8]["partition"], rows[10]["partition"])
        self.assertNotEqual(rows[2]["group"], rows[3]["group"])
        self.assertEqual(result["audit"]["duplicate_train_val_identities"]["CCO"], [0, 1])
        self.assertFalse(result["audit"]["independent_evaluation_verified"])
        self.assertEqual(sum(result["actual_rows"].values()), len(self.train))
        self.assertEqual(result["external_seed"], 42)
        self.assertEqual(len(result["source_digest_sha256"]), 64)

    def test_determinism_independent_of_input_order_and_targets(self):
        first = build_external_split(self.train, self.test)
        second = build_external_split(list(reversed(self.train)), list(reversed(self.test)))
        self.assertEqual(first, second)
        altered = [row(r["row_id"], r["smiles"]) for r in self.train]
        self.assertEqual(first, build_external_split(altered, self.test))
        altered[0]["smiles"] = "CCCO"
        self.assertNotEqual(first["source_digest_sha256"],
                            build_external_split(altered, self.test)["source_digest_sha256"])

    def test_test_overlap_invalid_molecules_and_ids_block(self):
        for test in ([row(100, "OCC")], [row(100, "not-a-smiles")],
                     [row(0, "CCBr")], [], [row(100, "")]):
            with self.subTest(test=test), self.assertRaises(SplitAuditError):
                build_external_split(self.train, test)
        with self.assertRaises(SplitAuditError):
            build_external_split([row(0, "invalid")], self.test)

    def test_infeasible_split_and_limited_group_counts(self):
        with self.assertRaises(SplitAuditError):
            build_external_split([row(0, "CCO"), row(1, "OCC"), row(2, "CCC")], self.test)
        manifest = build_external_split([row(0, "CCO"), row(1, "CCC"), row(2, "CCN")], self.test)
        self.assertEqual([len(manifest["partitions"][p]) for p in
                          ("development", "tuning", "calibration")], [1, 1, 1])

    def test_prior_test_use_must_not_be_silently_certified(self):
        with self.assertRaises(SplitAuditError):
            build_external_split(self.train, self.test, prior_test_use="incompatible")
        with self.assertRaises(ValueError):
            build_external_split(self.train, self.test, prior_test_use="no_known_use")
        result = build_external_split(self.train, self.test, prior_test_use="no_known_use",
                                      evidence="User-provided audit reference")
        self.assertFalse(result["audit"]["independent_evaluation_verified"])
        self.assertEqual(result["audit"]["prior_test_use_evidence"], "User-provided audit reference")

    def test_identity_preserves_stereochemistry_and_fragments(self):
        result = build_external_split(self.train, self.test)
        rows = {r["row_id"]: r for r in result["rows"]}
        self.assertNotEqual(rows[16]["identity"], rows[17]["identity"])
        self.assertIn(".", rows[18]["identity"])
        self.assertEqual(rows[18]["smiles"], "[Na+].[Cl-]")

    def test_exact_ratio_when_equal_sized_groups_allow_it(self):
        train = [row(i, "C" * (i + 1)) for i in range(100)]
        result = build_external_split(train, [row(100, "[He]")])
        self.assertEqual(result["actual_rows"],
                         {"development": 80, "tuning": 10, "calibration": 10})

    def test_external_persist_roundtrip_and_semantic_tampering(self):
        manifest = build_external_split(self.train, self.test)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "external.json"
            save_external_manifest(manifest, path)
            self.assertEqual(load_external_manifest(path), manifest)
            changed = copy.deepcopy(manifest)
            changed["audit"]["prior_test_use_evidence"] = "different evidence"
            changed["manifest_digest_sha256"] = _manifest_digest(changed)
            with self.assertRaises(FileExistsError):
                save_external_manifest(changed, path)
        mutations = []
        m = copy.deepcopy(manifest); m["protocol"] = "legacy"; mutations.append(m)
        m = copy.deepcopy(manifest); m["external_seed"] = 1; mutations.append(m)
        m = copy.deepcopy(manifest); m["ratios"]["tuning"] = 0.2; mutations.append(m)
        m = copy.deepcopy(manifest); m["identity_policy"] = "wrong"; mutations.append(m)
        m = copy.deepcopy(manifest); m["rows"][0]["official_split"] = "test"; mutations.append(m)
        m = copy.deepcopy(manifest); m["rows"][0]["partition"] = "test"; mutations.append(m)
        m = copy.deepcopy(manifest); m["rows"][0]["identity"] = "fake"; mutations.append(m)
        m = copy.deepcopy(manifest); m["audit"]["duplicate_train_val_identities"] = {}; mutations.append(m)
        m = copy.deepcopy(manifest); m["actual_rows"]["development"] += 1; mutations.append(m)
        m = copy.deepcopy(manifest); m["partitions"]["unexpected"] = []; mutations.append(m)
        m = copy.deepcopy(manifest); m["audit"]["prior_test_use"] = "no_known_use"; mutations.append(m)
        m = copy.deepcopy(manifest); m["audit"]["prior_test_use"] = "incompatible"; mutations.append(m)
        m = copy.deepcopy(manifest); m["audit"]["prior_test_use_evidence"] = "   "; mutations.append(m)
        m = copy.deepcopy(manifest); m["audit"]["prior_test_use"] = "unknown"; m["audit"]["prior_test_use_evidence"] = "   "; mutations.append(m)
        for bad in mutations:
            bad["manifest_digest_sha256"] = _manifest_digest(bad)
            with self.subTest(change=bad):
                with self.assertRaises(SplitAuditError):
                    validate_external_manifest(bad)

    def test_real_identity_contamination_detected_after_digest_recalculation(self):
        manifest = build_external_split(self.train, self.test)
        bad = copy.deepcopy(manifest)
        train_row = next(r for r in bad["rows"] if r["official_split"] == "train_val")
        test_row = next(r for r in bad["rows"] if r["official_split"] == "test")
        train_row["smiles"] = test_row["smiles"]
        from src.gnn.splits import _digest
        bad["source_digest_sha256"] = _digest([{
            "row_id": r["row_id"], "smiles": r["smiles"], "official_split": r["official_split"]
        } for r in sorted(bad["rows"], key=lambda x:x["row_id"])])
        bad["manifest_digest_sha256"] = _manifest_digest(bad)
        with self.assertRaises(SplitAuditError):
            validate_external_manifest(bad)


if __name__ == "__main__":
    unittest.main()
