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
    manifest = {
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
    manifest["manifest_digest_sha256"] = _manifest_digest(manifest)
    validate_external_manifest(manifest)
    return manifest

_INTERNAL_SEEDS = (1, 2, 3, 4, 5)
_INTERNAL_PARTITIONS = ("train", "validation")
_INTERNAL_RATIOS = (0.875, 0.125)


def _manifest_digest(manifest):
    payload = {key: value for key, value in manifest.items() if key != "manifest_digest_sha256"}
    return _digest(payload)


def build_internal_splits(external_manifest):
    """Build and freeze internal train/validation partitions for seeds 1–5."""
    validate_external_manifest(external_manifest)
    development = [row for row in external_manifest["rows"]
                   if row["partition"] == "development"]
    groups = defaultdict(list)
    for row in development:
        groups[row["group"]].append(row)
    if len(groups) < 2:
        raise SplitAuditError("At least two independent development groups are required.")
    targets = [len(development) * ratio for ratio in _INTERNAL_RATIOS]
    splits = {}
    for seed in _INTERNAL_SEEDS:
        ordered = sorted(groups.items(), key=lambda item: (
            -len(item[1]), hashlib.sha256(f"{seed}:{item[0]}".encode()).hexdigest(), item[0]))
        counts = [0, 0]
        group_assignment = {}
        for index, (group, members) in enumerate(ordered):
            empty = [i for i, count in enumerate(counts) if count == 0]
            remaining = len(ordered) - index
            candidates = empty if remaining == len(empty) else range(2)
            chosen = min(candidates, key=lambda i: (
                sum(abs(counts[j] + (len(members) if i == j else 0) - targets[j])
                    for j in range(2)), i))
            counts[chosen] += len(members)
            group_assignment[group] = _INTERNAL_PARTITIONS[chosen]
        partitions = {name: sorted(row["row_id"] for row in development
                                   if group_assignment[row["group"]] == name)
                      for name in _INTERNAL_PARTITIONS}
        splits[str(seed)] = {
            "seed": seed,
            "partitions": partitions,
            "group_assignment": dict(sorted(group_assignment.items())),
            "actual_rows": dict(zip(_INTERNAL_PARTITIONS, counts)),
            "target_rows": dict(zip(_INTERNAL_PARTITIONS, targets)),
            "row_deviation": {name: counts[i] - targets[i]
                              for i, name in enumerate(_INTERNAL_PARTITIONS)},
        }
    manifest = {
        "manifest_version": 1,
        "protocol": external_manifest["protocol"],
        "external_manifest_digest_sha256": external_manifest["manifest_digest_sha256"],
        "internal_algorithm": "murcko_group_size_greedy_seeded_absolute_deviation_v1",
        "identity_policy": external_manifest["identity_policy"],
        "rdkit_version": external_manifest["rdkit_version"],
        "seeds": list(_INTERNAL_SEEDS),
        "ratios": dict(zip(_INTERNAL_PARTITIONS, _INTERNAL_RATIOS)),
        "development_row_ids": sorted(row["row_id"] for row in development),
        "splits": splits,
    }
    manifest["manifest_digest_sha256"] = _manifest_digest(manifest)
    validate_internal_manifest(manifest, external_manifest)
    return manifest


def validate_external_manifest(manifest):
    """Validate external assignment coverage, group integrity and content digest."""
    if not isinstance(manifest, Mapping) or manifest.get("manifest_version") != 1:
        raise SplitAuditError("Unsupported external manifest.")
    rows = manifest.get("rows")
    partitions = manifest.get("partitions")
    if not isinstance(rows, list) or not isinstance(partitions, Mapping):
        raise SplitAuditError("External manifest rows or partitions are malformed.")
    if _manifest_digest(manifest) != manifest.get("manifest_digest_sha256"):
        raise SplitAuditError("External manifest digest mismatch.")
    by_id = {}
    group_partition = {}
    for row in rows:
        if not isinstance(row, Mapping) or row.get("partition") not in (*_PARTITIONS, "test"):
            raise SplitAuditError("Invalid row assignment in external manifest.")
        row_id = row.get("row_id")
        if type(row_id) is not int or row_id in by_id:
            raise SplitAuditError("Invalid or duplicated row_id in external manifest.")
        by_id[row_id] = row
        group = row.get("group")
        if row["partition"] != "test":
            previous = group_partition.setdefault(group, row["partition"])
            if previous != row["partition"]:
                raise SplitAuditError("A scaffold/identity group crosses external partitions.")
    expected = {name: sorted(row_id for row_id, row in by_id.items()
                              if row["partition"] == name) for name in (*_PARTITIONS, "test")}
    if expected != {name: list(partitions.get(name, [])) for name in (*_PARTITIONS, "test")}:
        raise SplitAuditError("External partition lists do not match row assignments.")
    if any(not expected[name] for name in (*_PARTITIONS, "test")):
        raise SplitAuditError("External manifest contains an empty partition.")
    if manifest.get("audit", {}).get("test_train_val_identity_overlap"):
        raise SplitAuditError("External manifest records identity contamination.")
    return True


def validate_internal_manifest(manifest, external_manifest):
    """Check internal manifest digest, seed set, coverage and scaffold isolation."""
    validate_external_manifest(external_manifest)
    if not isinstance(manifest, Mapping) or manifest.get("manifest_version") != 1:
        raise SplitAuditError("Unsupported internal manifest.")
    if _manifest_digest(manifest) != manifest.get("manifest_digest_sha256"):
        raise SplitAuditError("Internal manifest digest mismatch.")
    if manifest.get("external_manifest_digest_sha256") != external_manifest["manifest_digest_sha256"]:
        raise SplitAuditError("Internal manifest references a different external manifest.")
    if manifest.get("seeds") != list(_INTERNAL_SEEDS):
        raise SplitAuditError("Internal manifest must contain seeds 1–5 in canonical order.")
    dev = {row["row_id"]: row for row in external_manifest["rows"]
           if row["partition"] == "development"}
    if manifest.get("development_row_ids") != sorted(dev):
        raise SplitAuditError("Internal manifest development coverage mismatch.")
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping) or set(splits) != {str(s) for s in _INTERNAL_SEEDS}:
        raise SplitAuditError("Internal manifest is missing seed assignments.")
    for seed in _INTERNAL_SEEDS:
        split = splits[str(seed)]
        parts = split.get("partitions", {})
        train, validation = parts.get("train"), parts.get("validation")
        if not isinstance(train, list) or not isinstance(validation, list):
            raise SplitAuditError(f"Malformed partitions for seed {seed}.")
        if not train or not validation or set(train) & set(validation):
            raise SplitAuditError(f"Empty or overlapping internal partitions for seed {seed}.")
        if set(train) | set(validation) != set(dev):
            raise SplitAuditError(f"Internal coverage mismatch for seed {seed}.")
        if split.get("seed") != seed or not isinstance(split.get("group_assignment"), Mapping):
            raise SplitAuditError(f"Invalid seed metadata for seed {seed}.")
        group_sides = {}
        for label, ids in (("train", train), ("validation", validation)):
            for row_id in ids:
                if row_id not in dev:
                    raise SplitAuditError(f"Unknown development row_id {row_id}.")
                group = dev[row_id]["group"]
                if group in group_sides and group_sides[group] != label:
                    raise SplitAuditError(f"Scaffold leakage in seed {seed}.")
                group_sides[group] = label
        expected_assignment = {group: side for group, side in sorted(group_sides.items())}
        if dict(split["group_assignment"]) != expected_assignment:
            raise SplitAuditError(f"Group assignment metadata mismatch for seed {seed}.")
        actual = {"train": len(train), "validation": len(validation)}
        if split.get("actual_rows") != actual:
            raise SplitAuditError(f"Partition size metadata mismatch for seed {seed}.")
    return True


def save_internal_manifest(manifest, path, external_manifest):
    """Write a validated frozen internal manifest without overwriting content."""
    from pathlib import Path
    validate_internal_manifest(manifest, external_manifest)
    target = Path(path)
    content = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False,
                         allow_nan=False) + "\n"
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise FileExistsError(f"Refusing to overwrite unreadable manifest: {target}") from exc
        if existing != manifest:
            raise FileExistsError(f"Refusing to overwrite frozen manifest: {target}")
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target


def load_internal_manifest(path, external_manifest):
    """Load a frozen internal manifest and validate its digest and provenance."""
    from pathlib import Path
    try:
        manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SplitAuditError("Could not load internal manifest JSON.") from exc
    validate_internal_manifest(manifest, external_manifest)
    return manifest


def intersect_internal_split_cache(manifest, seed, cache_row_ids, external_manifest):
    """Return used/excluded original row IDs; never reassign missing cache rows."""
    validate_internal_manifest(manifest, external_manifest)
    key = str(seed)
    if key not in manifest["splits"]:
        raise SplitAuditError(f"Seed {seed!r} is not present in the frozen manifest.")
    if isinstance(cache_row_ids, (str, bytes)):
        raise ValueError("cache_row_ids must be an iterable of integer row IDs.")
    cache = list(cache_row_ids)
    if any(type(row_id) is not int or row_id < 0 for row_id in cache):
        raise ValueError("cache row IDs must be non-negative integers.")
    if len(set(cache)) != len(cache):
        raise ValueError("cache row IDs must be unique.")
    cache_set = set(cache)
    split = manifest["splits"][key]["partitions"]
    return {name: {"assigned_row_ids": list(ids),
                   "used_row_ids": [row_id for row_id in ids if row_id in cache_set],
                   "excluded_row_ids": [row_id for row_id in ids if row_id not in cache_set]}
            for name, ids in split.items()}
