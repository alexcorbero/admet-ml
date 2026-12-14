"""External scaffold partitioning for the calibrated protocol (T17.2).

Only row_id and SMILES are accessed. This module does not consume labels,
produce internal splits, access graph caches, or write artifacts.
"""

from collections import defaultdict
from collections.abc import Mapping
import hashlib
import json

from rdkit import Chem, rdBase
from rdkit.Chem.Scaffolds import MurckoScaffold


_PARTITIONS = ("development", "tuning", "calibration")
_RATIOS = (0.8, 0.1, 0.1)


class SplitAuditError(ValueError):
    """The external split cannot be constructed without violating its contract."""


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _prepare_rows(rows, official_split):
    prepared = []
    for row in rows:
        if not isinstance(row, Mapping):
            raise SplitAuditError("Each row must be a mapping with row_id and smiles.")
        try:
            row_id, smiles = row["row_id"], row["smiles"]
        except KeyError as exc:
            raise SplitAuditError(f"Missing required field: {exc.args[0]}.") from exc
        if isinstance(row_id, bool) or not isinstance(row_id, int) or row_id < 0:
            raise SplitAuditError(f"Invalid row_id: {row_id!r}.")
        if not isinstance(smiles, str) or not smiles.strip():
            raise SplitAuditError(f"Unresolvable SMILES for row_id={row_id}.")
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError("empty or invalid molecule")
            identity = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            scaffold = MurckoScaffold.GetScaffoldForMol(mol)
            scaffold_smiles = Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)
        except Exception as exc:
            raise SplitAuditError(f"Unresolvable SMILES for row_id={row_id}.") from exc
        if not identity:
            raise SplitAuditError(f"Unresolvable SMILES for row_id={row_id}.")
        # Distinguish the namespace of an acyclic identity from a scaffold.
        group = ("scaffold:" + scaffold_smiles if scaffold_smiles
                 else "identity:" + identity)
        prepared.append({"row_id": row_id, "smiles": smiles, "official_split": official_split,
                         "identity": identity, "scaffold": scaffold_smiles, "group": group})
    return prepared


def build_external_split(train_val_rows, test_rows, *, prior_test_use="unknown", evidence=None):
    """Construct a deterministic external manifest from original row mappings.

    ``prior_test_use`` is caller-reported: unknown, no_known_use, or incompatible.
    A no_known_use report requires documentary evidence; it is recorded, not
    independently verified. Incompatible use, invalid identities, and overlaps
    raise SplitAuditError. A clean identity audit alone does not establish test
    independence. No input fields other than row_id and smiles are accessed.
    """
    if prior_test_use not in ("unknown", "no_known_use", "incompatible"):
        raise ValueError("Invalid prior_test_use status.")
    if evidence is not None and (not isinstance(evidence, str) or not evidence.strip()):
        raise ValueError("evidence must be a non-empty string or None.")
    if prior_test_use == "no_known_use" and evidence is None:
        raise ValueError("A no_known_use report requires evidence.")
    if prior_test_use == "incompatible":
        raise SplitAuditError("Prior test use is incompatible with independent evaluation.")
    train = _prepare_rows(train_val_rows, "train_val")
    test = _prepare_rows(test_rows, "test")
    if not train or not test:
        raise SplitAuditError("Both original train_val and official test must be nonempty.")
    rows = train + test
    if len({r["row_id"] for r in rows}) != len(rows):
        raise SplitAuditError("row_id values must be unique across official splits.")
    train_ids = {r["identity"] for r in train}
    test_ids = {r["identity"] for r in test}
    overlap = sorted(train_ids & test_ids)
    if overlap:
        raise SplitAuditError(f"Official test overlaps train_val by identity: {overlap!r}")

    groups = defaultdict(list)
    for row in train:
        groups[row["group"]].append(row)
    if len(groups) < 3:
        raise SplitAuditError("At least three independent groups are required.")
    # SHA-256 provides a stable seeded tie-break independent of Python's hash.
    def group_order(item):
        group, members = item
        tie = hashlib.sha256(("42:" + group).encode("utf-8")).hexdigest()
        return (-len(members), tie, group)

    ordered_groups = sorted(groups.items(), key=group_order)
    targets = [len(train) * ratio for ratio in _RATIOS]
    counts = [0, 0, 0]
    assignment = {}
    for index, (group, members) in enumerate(ordered_groups):
        empty = [i for i, count in enumerate(counts) if count == 0]
        remaining = len(ordered_groups) - index
        candidates = empty if remaining == len(empty) else range(3)
        # Minimize total absolute deviation after assignment; partition order
        # resolves equal objectives. Reserve final groups for empty partitions.
        chosen = min(candidates, key=lambda i: (
            sum(abs(counts[j] + (len(members) if i == j else 0) - targets[j])
                for j in range(3)), i))
        counts[chosen] += len(members)
        assignment[group] = _PARTITIONS[chosen]

    annotated = [{**row, "partition": assignment[row["group"]]} for row in train]
    annotated += [{**row, "partition": "test"} for row in test]
    annotated.sort(key=lambda row: row["row_id"])
    partitions = {name: [r["row_id"] for r in annotated if r["partition"] == name]
                  for name in (*_PARTITIONS, "test")}
    def duplicates_for(rows):
        identity_rows = defaultdict(list)
        for row in rows:
            identity_rows[row["identity"]].append(row["row_id"])
        return {identity: sorted(ids) for identity, ids in sorted(identity_rows.items())
                if len(ids) > 1}
    original_rows = [{key: row[key] for key in ("row_id", "smiles", "official_split")}
                     for row in sorted(rows, key=lambda row: row["row_id"])]
    return {
        "manifest_version": 1,
        "protocol": "calibrated_80_10_10",
        "identity_policy": "rdkit_canonical_isomeric_smiles_v1",
        "rdkit_version": rdBase.rdkitVersion,
        "external_seed": 42,
        "algorithm": "murcko_group_size_greedy_absolute_deviation_v1",
        "tie_break": "sha256(42:group) then group; partition order development,tuning,calibration",
        "empty_partition_policy": "reserve final groups for empty partitions",
        "source_digest_sha256": _digest(original_rows),
        "ratios": dict(zip(_PARTITIONS, _RATIOS)),
        "target_rows": dict(zip(_PARTITIONS, targets)),
        "actual_rows": dict(zip(_PARTITIONS, counts)),
        "row_deviation": {name: counts[i] - targets[i] for i, name in enumerate(_PARTITIONS)},
        "partitions": partitions,
        "rows": annotated,
        "audit": {"duplicate_train_val_identities": duplicates_for(train),
                  "duplicate_test_identities": duplicates_for(test),
                  "test_train_val_identity_overlap": [],
                  "prior_test_use": prior_test_use, "prior_test_use_evidence": evidence,
                  "independent_evaluation_verified": False,
                  "independence_note": "Caller report is not independently verified."},
    }
