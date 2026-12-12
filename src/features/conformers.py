import math

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem


def generate_conformers(
    mol: Chem.Mol,
    n_conformers: int = 5,
    random_seed: int = 42,
    prune_rms_thresh: float = 0.5,
    num_threads: int = 1,
) -> tuple[Chem.Mol, list[int]]:
    """Add explicit hydrogens and generate reproducible ETKDGv3 conformers."""
    if mol is None:
        raise ValueError("mol must not be None.")
    if n_conformers < 1:
        raise ValueError("n_conformers must be at least 1.")
    if num_threads < 1:
        raise ValueError("num_threads must be at least 1.")

    mol = Chem.AddHs(Chem.Mol(mol))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(random_seed)
    params.pruneRmsThresh = float(prune_rms_thresh)
    params.numThreads = int(num_threads)

    conf_ids = list(AllChem.EmbedMultipleConfs(
        mol, numConfs=int(n_conformers), params=params
    ))
    if not conf_ids:
        raise ValueError("No conformers could be generated.")
    return mol, [int(conf_id) for conf_id in conf_ids]


def optimize_conformers(
    mol: Chem.Mol,
    force_field: str = "MMFF",
    max_iters: int = 200,
    num_threads: int = 1,
) -> list[tuple[int, float]]:
    """Optimize all conformers; status 0 denotes successful convergence."""
    if mol is None:
        raise ValueError("mol must not be None.")
    if max_iters < 1 or num_threads < 1:
        raise ValueError("max_iters and num_threads must be positive.")

    force_field = force_field.upper()
    if force_field == "MMFF":
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            raise ValueError("MMFF parameters are not available for this molecule.")
        results = AllChem.MMFFOptimizeMoleculeConfs(
            mol, numThreads=int(num_threads), maxIters=int(max_iters)
        )
    elif force_field == "UFF":
        if not AllChem.UFFHasAllMoleculeParams(mol):
            raise ValueError("UFF parameters are not available for this molecule.")
        results = AllChem.UFFOptimizeMoleculeConfs(
            mol, numThreads=int(num_threads), maxIters=int(max_iters)
        )
    else:
        raise ValueError("force_field must be either 'MMFF' or 'UFF'.")
    return [(int(status), float(energy)) for status, energy in results]


def get_conformer_energies(
    optimization_results: list[tuple[int, float]],
) -> list[float]:
    return [float(energy) for _, energy in optimization_results]


def get_lowest_energy_conformer(
    conf_ids: list[int],
    optimization_results: list[tuple[int, float]],
) -> int:
    """Return the RDKit conf_id of the lowest-energy converged finite result."""
    if len(conf_ids) != len(optimization_results):
        raise ValueError("conf_ids and optimization_results must have the same length.")
    if not conf_ids:
        raise ValueError("At least one conformer is required.")

    candidates = []
    for position, result in enumerate(optimization_results):
        try:
            status, energy = result
            energy = float(energy)
        except (TypeError, ValueError, OverflowError):
            continue
        if status == 0 and math.isfinite(energy):
            candidates.append((position, energy))
    if not candidates:
        raise ValueError("No converged conformer with a finite energy is available.")
    best_position, _ = min(candidates, key=lambda item: item[1])
    return int(conf_ids[best_position])


def keep_only_conformer(mol: Chem.Mol, conf_id: int) -> Chem.Mol:
    """Return a copy containing exactly the selected RDKit conformer ID."""
    if mol is None:
        raise ValueError("mol must not be None.")
    available_ids = [int(conf.GetId()) for conf in mol.GetConformers()]
    if int(conf_id) not in available_ids:
        raise ValueError(f"Conformer {conf_id} is not present in the molecule.")
    selected = Chem.Mol(mol)
    for conformer in list(selected.GetConformers()):
        if int(conformer.GetId()) != int(conf_id):
            selected.RemoveConformer(int(conformer.GetId()))
    if [int(conf.GetId()) for conf in selected.GetConformers()] != [int(conf_id)]:
        raise RuntimeError("Failed to retain exactly the selected conformer.")
    return selected


def validate_conformer_geometry(
    mol: Chem.Mol,
    conf_id: int,
    min_pairwise_distance: float = 0.05,
) -> np.ndarray:
    """Return finite coordinates, rejecting malformed or overlapping geometries."""
    if mol is None:
        raise ValueError("mol must not be None.")
    if not math.isfinite(float(min_pairwise_distance)) or min_pairwise_distance < 0:
        raise ValueError("min_pairwise_distance must be finite and non-negative.")
    try:
        positions = np.asarray(mol.GetConformer(int(conf_id)).GetPositions(), dtype=float)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"Conformer {conf_id} is not present in the molecule.") from exc

    expected = (mol.GetNumAtoms(), 3)
    if positions.shape != expected:
        raise ValueError(f"Coordinates must have shape {expected}; got {positions.shape}.")
    if not np.isfinite(positions).all():
        raise ValueError("Conformer contains non-finite coordinates.")
    if positions.shape[0] < 2:
        raise ValueError("A valid molecular geometry requires at least two atoms.")

    delta = positions[:, None, :] - positions[None, :, :]
    distances = np.linalg.norm(delta, axis=-1)
    pair_distances = distances[np.triu_indices(positions.shape[0], k=1)]
    if not np.isfinite(pair_distances).all():
        raise ValueError("Pairwise distances contain NaN or Inf.")
    if np.any(pair_distances < float(min_pairwise_distance)):
        raise ValueError(
            "Degenerate conformer: two atoms are closer than "
            f"{min_pairwise_distance} Angstrom."
        )
    return positions


def remove_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    """Remove hydrogens; do not use for G7 conformer preparation."""
    return Chem.RemoveHs(mol)


def inspect_legacy_geometry(mol, conf_id, min_pairwise_distance=0.05):
    """Check coordinate integrity; report historical-policy anomalies without excluding."""
    positions = np.asarray(mol.GetConformer(int(conf_id)).GetPositions(), dtype=float)
    expected = (mol.GetNumAtoms(), 3)
    if positions.shape != expected or expected[0] == 0:
        raise ValueError(f"Invalid conformer coordinate shape: {positions.shape}; expected {expected} with at least one atom.")
    if not np.isfinite(positions).all():
        raise ValueError("Conformer contains non-finite coordinates.")
    if len(positions) == 1:
        return ["single_atom"]
    i, j = np.triu_indices(len(positions), k=1)
    distances = np.linalg.norm(positions[i] - positions[j], axis=1)
    if not np.isfinite(distances).all():
        raise ValueError("Pairwise distances contain NaN or Inf.")
    return ["close_atom_pair"] if np.any(distances < min_pairwise_distance) else []



def select_lowest_converged_conformer(conf_ids, optimization_results):
    """
    Return (real RDKit conf_id, energy) for the lowest-energy converged
    conformer. Return None if no status-0 result has a finite energy.
    """
    if len(conf_ids) != len(optimization_results):
        raise ValueError(
            "Conformer IDs and optimization results are misaligned."
        )

    eligible = []
    for position, result in enumerate(optimization_results):
        try:
            status, energy = result
            energy = float(energy)
        except (TypeError, ValueError, OverflowError):
            continue

        if int(status) == 0 and np.isfinite(energy):
            eligible.append((position, energy))

    if not eligible:
        return None

    # This helper now returns the actual RDKit conformer ID, not a position.
    best_conf_id = get_lowest_energy_conformer(
        conf_ids,
        optimization_results,
    )

    # Recover the corresponding result position only to retrieve its energy.
    best_position = conf_ids.index(best_conf_id)
    best_energy = float(optimization_results[best_position][1])

    if not np.isfinite(best_energy):
        raise RuntimeError("Selected conformer has a non-finite energy.")

    return int(best_conf_id), best_energy


def prepare_3d_molecule(
    source_mol,
    random_seed=42,
    n_conformers=5,
    prune_rms_thresh=0.5,
    embedding_num_threads=1,
    optimization_num_threads=0,
    max_iters=200,
    min_pairwise_distance=0.05,
):
    """
    Generate conformers and select MMFF, UFF, or ETKDG fallback.

    Returns a dictionary containing the molecule, selected RDKit conf_id,
    method metadata, or a structured failure.
    """
    stage = "conformer_embedding"

    try:
        mol_3d, conf_ids = generate_conformers(
            source_mol,
            n_conformers=n_conformers,
            random_seed=random_seed,
            prune_rms_thresh=prune_rms_thresh,
            num_threads=embedding_num_threads,
        )

        stage = "force_field_optimization"

        # 1. Prefer MMFF when parameters are available.
        if AllChem.MMFFHasAllMoleculeParams(mol_3d):
            attempted_force_field = "MMFF"

            results = AllChem.MMFFOptimizeMoleculeConfs(
                mol_3d,
                maxIters=max_iters,
                numThreads=optimization_num_threads,
            )

            selected = select_lowest_converged_conformer(
                conf_ids,
                results,
            )

            if selected is not None:
                conf_id, energy = selected
                method = "MMFF"
                force_field = "MMFF"
                fallback_reason = None
            else:
                # Match 03_feature_engineering: do not try UFF here.
                conf_id = int(conf_ids[0])
                energy = None
                method = "ETKDG_fallback"
                force_field = None
                fallback_reason = "MMFF produced no converged conformer with finite energy."

        # 2. Try UFF only when MMFF parameters are unavailable.
        elif AllChem.UFFHasAllMoleculeParams(mol_3d):
            attempted_force_field = "UFF"

            results = AllChem.UFFOptimizeMoleculeConfs(
                mol_3d,
                maxIters=max_iters,
                numThreads=optimization_num_threads,
            )

            selected = select_lowest_converged_conformer(
                conf_ids,
                results,
            )

            if selected is not None:
                conf_id, energy = selected
                method = "UFF"
                force_field = "UFF"
                fallback_reason = None
            else:
                conf_id = int(conf_ids[0])
                energy = None
                method = "ETKDG_fallback"
                force_field = None
                fallback_reason = "UFF produced no converged conformer with finite energy."

        # 3. No force-field parameters are available.
        else:
            attempted_force_field = None
            conf_id = int(conf_ids[0])
            energy = None
            method = "ETKDG_fallback"
            force_field = None
            fallback_reason = "Neither MMFF nor UFF parameters are available."

        if int(conf_id) not in [int(value) for value in conf_ids]:
            raise RuntimeError("Selected conf_id is not present in the generated molecule.")

        stage = "geometry_validation"
        geometry_warnings = inspect_legacy_geometry(
            mol_3d, conf_id, min_pairwise_distance=min_pairwise_distance
        )
        stage = "selected_conformer_persistence"
        selected_mol = keep_only_conformer(mol_3d, conf_id)
        if selected_mol.GetNumConformers() != 1:
            raise RuntimeError("Expected exactly one persisted conformer.")
        if int(selected_mol.GetConformer().GetId()) != int(conf_id):
            raise RuntimeError("The selected RDKit conf_id was not preserved during persistence.")
        return {
            "mol": selected_mol,
            "conf_id": int(conf_id),
            "conformer_method": method,
            "force_field": force_field,
            "force_field_attempted": attempted_force_field,
            "energy": energy,
            "fallback_reason": fallback_reason,
            "geometry_warnings": geometry_warnings,
            "failure": None,
        }

    except Exception as exc:
        # Preserve the notebook's original outer error stage for unexpected
        # exceptions during embedding/optimization.
        if stage in {"conformer_embedding", "force_field_optimization"} and not isinstance(exc, (ValueError, RuntimeError)):
            stage = "conformer_preparation"
        return {
            "mol": None,
            "conf_id": None,
            "conformer_method": None,
            "force_field": None,
            "force_field_attempted": None,
            "energy": None,
            "fallback_reason": None,
            "geometry_warnings": None,
            "failure": {
                "stage": stage,
                "error_type": type(exc).__name__,
                "reason": str(exc),
            },
        }