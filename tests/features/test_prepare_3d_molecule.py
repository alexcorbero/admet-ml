"""T16.1: historical conformer policy, including in-place fallbacks."""
import ast
import importlib.util
import json
import pickle
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np


def load_with_fake_rdkit():
    rdkit = types.ModuleType('rdkit')
    chem = types.ModuleType('rdkit.Chem')
    chem.Mol = object
    chem.AllChem = types.ModuleType('rdkit.Chem.AllChem')
    rdkit.Chem = chem
    name = '_test_conformer_policy_without_rdkit'
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[2] / 'src/features/conformers.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'rdkit': rdkit, 'rdkit.Chem': chem, 'rdkit.Chem.AllChem': chem.AllChem}):
        spec.loader.exec_module(module)
    return module


class FakeConformer:
    def __init__(self, conf_id, positions):
        self.conf_id = conf_id
        self.positions = np.asarray(positions, dtype=float)
    def GetId(self):
        return self.conf_id
    def GetPositions(self):
        return self.positions


class FakeMol:
    def __init__(self, conformers):
        self.conformers = {c.GetId(): c for c in conformers}
    def GetConformer(self, conf_id=None):
        return self.conformers[next(iter(self.conformers)) if conf_id is None else conf_id]
    def GetNumConformers(self):
        return len(self.conformers)
    def GetNumAtoms(self):
        return len(next(iter(self.conformers.values())).positions)
    def GetAtoms(self):
        return [types.SimpleNamespace(GetAtomicNum=lambda number=atomic_number: number)
                for atomic_number in (6, 6)]


class SharedConformerPolicyTests(unittest.TestCase):
    def setUp(self):
        self.module = load_with_fake_rdkit()
        self.mol = FakeMol([FakeConformer(7, [[0, 0, 0], [1, 0, 0]]),
                            FakeConformer(13, [[0, 0, 0], [2, 0, 0]])])
        self.module.generate_conformers = Mock(return_value=(self.mol, [7, 13]))
        self.module.keep_only_conformer = Mock(side_effect=lambda mol, conf_id: FakeMol([mol.GetConformer(conf_id)]))
        self.ff = self.module.AllChem
        self.ff.MMFFHasAllMoleculeParams = Mock(return_value=True)
        self.ff.UFFHasAllMoleculeParams = Mock(return_value=True)
        self.ff.MMFFOptimizeMoleculeConfs = Mock(return_value=[(0, 10.0), (0, -5.0)])
        self.ff.UFFOptimizeMoleculeConfs = Mock(return_value=[(0, 10.0), (0, -5.0)])

    def test_mmff_selects_real_id_and_forwards_historical_defaults(self):
        source = object()
        result = self.module.prepare_3d_molecule(source)
        self.module.generate_conformers.assert_called_once_with(source, n_conformers=5, random_seed=42,
                                                               prune_rms_thresh=0.5, num_threads=1)
        self.ff.MMFFOptimizeMoleculeConfs.assert_called_once_with(self.mol, maxIters=200, numThreads=0)
        self.ff.UFFHasAllMoleculeParams.assert_not_called()
        self.assertEqual((result['conf_id'], result['energy'], result['conformer_method']), (13, -5.0, 'MMFF'))
        self.assertEqual(result['mol'].GetConformer().GetId(), 13)
        self.assertEqual(result['geometry_warnings'], [])
        self.assertIsNone(result['failure'])

    def test_mmff_fallback_keeps_in_place_coordinates_and_never_tries_uff(self):
        def no_convergence(mol, **kwargs):
            mol.GetConformer(7).positions[1] = [3., 0, 0]
            return [(1, 10.), (0, float('nan'))]
        self.ff.MMFFOptimizeMoleculeConfs.side_effect = no_convergence
        result = self.module.prepare_3d_molecule(object())
        self.assertEqual(result['conf_id'], 7)
        self.assertEqual(result['conformer_method'], 'ETKDG_fallback')
        self.assertEqual(result['force_field_attempted'], 'MMFF')
        self.assertIsNone(result['force_field']); self.assertIsNone(result['energy'])
        self.assertEqual(result['fallback_reason'], 'MMFF produced no converged conformer with finite energy.')
        np.testing.assert_array_equal(result['mol'].GetConformer().positions[1], [3, 0, 0])
        self.ff.UFFHasAllMoleculeParams.assert_not_called()

    def test_uff_success_fallback_and_missing_parameters(self):
        self.ff.MMFFHasAllMoleculeParams.return_value = False
        result = self.module.prepare_3d_molecule(object())
        self.assertEqual((result['conf_id'], result['force_field']), (13, 'UFF'))
        def uff_no_convergence(mol, **kwargs):
            mol.GetConformer(7).positions[1] = [4., 0, 0]
            return [(1, 0), (0, float('inf'))]
        self.ff.UFFOptimizeMoleculeConfs.side_effect = uff_no_convergence
        result = self.module.prepare_3d_molecule(object())
        self.assertEqual((result['conf_id'], result['force_field_attempted']), (7, 'UFF'))
        np.testing.assert_array_equal(result['mol'].GetConformer().positions[1], [4, 0, 0])
        self.assertEqual(result['fallback_reason'], 'UFF produced no converged conformer with finite energy.')
        self.ff.UFFHasAllMoleculeParams.return_value = False
        result = self.module.prepare_3d_molecule(object())
        self.assertEqual(result['conf_id'], 7)
        self.assertIsNone(result['force_field_attempted'])
        self.assertEqual(result['fallback_reason'], 'Neither MMFF nor UFF parameters are available.')

    def test_legacy_geometry_and_failure_stages(self):
        single = FakeMol([FakeConformer(3, [[0, 0, 0]])])
        close = FakeMol([FakeConformer(3, [[0, 0, 0], [0.01, 0, 0]])])
        planar = FakeMol([FakeConformer(3, [[0, 0, 0], [1, 0, 0], [0, 1, 0]])])
        self.assertEqual(self.module.inspect_legacy_geometry(single, 3), ['single_atom'])
        self.assertEqual(self.module.inspect_legacy_geometry(close, 3), ['close_atom_pair'])
        self.assertEqual(self.module.inspect_legacy_geometry(planar, 3), [])
        self.mol.GetConformer(13).positions[0, 0] = np.nan
        result = self.module.prepare_3d_molecule(object())
        self.assertEqual(result['failure']['stage'], 'geometry_validation')
        self.module.generate_conformers.side_effect = ValueError('embed failed')
        result = self.module.prepare_3d_molecule(object())
        self.assertEqual(result['failure'], {'stage': 'conformer_embedding', 'error_type': 'ValueError', 'reason': 'embed failed'})
        self.module.generate_conformers.side_effect = None
        self.ff.MMFFOptimizeMoleculeConfs.side_effect = RuntimeError('optim failed')
        self.assertEqual(self.module.prepare_3d_molecule(object())['failure']['stage'], 'force_field_optimization')
        self.ff.MMFFOptimizeMoleculeConfs.side_effect = None
        self.mol.GetConformer(13).positions[0, 0] = 0
        self.module.keep_only_conformer.side_effect = RuntimeError('persist failed')
        self.assertEqual(self.module.prepare_3d_molecule(object())['failure']['stage'], 'selected_conformer_persistence')

    def test_notebook_record_schema_and_failure_metadata(self):
        path = Path(__file__).resolve().parents[2] / 'notebooks/prepare_conformers.ipynb'
        notebook = json.loads(path.read_text())
        code = '\n'.join(''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code')
        tree = ast.parse(code)
        record = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'prepare_record')
        namespace = {
            'pd': types.SimpleNamespace(isna=lambda value: value is None),
            'np': np, 'Chem': types.SimpleNamespace(MolFromSmiles=lambda smiles: object()),
            'prepare_3d_molecule': self.module.prepare_3d_molecule,
            'BASE_SEED': 42, 'N_CONFORMERS': 5, 'PRUNE_RMS_THRESH': .5,
            'EMBEDDING_NUM_THREADS': 1, 'OPTIMIZATION_NUM_THREADS': 0,
            'MAX_ITERS': 200, 'MIN_PAIRWISE_DISTANCE_ANGSTROM': .05,
        }
        exec(compile(ast.Module(body=[record], type_ignores=[]), str(path), 'exec'), namespace)
        row = {'mol_id': 'a', 'smiles': 'CC', 'y': -1.5, 'split': 'train_val'}
        result, failure = namespace['prepare_record'](row, 12)
        self.assertIsNone(failure)
        self.assertEqual(set(result), {'input_row_index', 'mol_id', 'smiles', 'y', 'split', 'seed',
            'mol', 'conf_id', 'conformer_method', 'force_field', 'force_field_attempted',
            'energy', 'fallback_reason', 'geometry_warnings', 'num_atoms', 'num_heavy_atoms',
            'num_explicit_hydrogens'})
        self.assertEqual((result['input_row_index'], result['seed'], result['conf_id']), (12, 42, 13))
        self.assertEqual((result['num_atoms'], result['num_heavy_atoms'], result['num_explicit_hydrogens']), (2, 2, 0))
        self.module.generate_conformers.side_effect = ValueError('embed failed')
        result, failure = namespace['prepare_record'](row, 12)
        self.assertIsNone(result)
        self.assertEqual((failure['stage'], failure['reason']), ('conformer_embedding', 'embed failed'))

    def test_unaligned_results_and_custom_settings(self):
        self.assertRaises(ValueError, self.module.select_lowest_converged_conformer, [7, 13], [(0, 0)])
        self.ff.MMFFOptimizeMoleculeConfs.return_value = [(0, 0)]
        result = self.module.prepare_3d_molecule(object(), random_seed=11, n_conformers=3,
            prune_rms_thresh=0.2, embedding_num_threads=2, optimization_num_threads=1, max_iters=10)
        self.assertEqual(result['failure']['stage'], 'force_field_optimization')
        self.module.generate_conformers.assert_called_once_with(unittest.mock.ANY, n_conformers=3,
            random_seed=11, prune_rms_thresh=0.2, num_threads=2)
        self.ff.MMFFOptimizeMoleculeConfs.assert_called_once_with(self.mol, maxIters=10, numThreads=1)


@unittest.skipUnless(importlib.util.find_spec('rdkit'), 'RDKit is not installed')
class RealRDKitParityTests(unittest.TestCase):
    def test_historical_policy_roundtrip(self):
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from src.features.conformers import generate_conformers, get_lowest_energy_conformer, prepare_3d_molecule
        for smiles in ('CCO', 'CC(=O)O', '[Na+]'):
            with self.subTest(smiles=smiles):
                source = Chem.MolFromSmiles(smiles)
                legacy_mol, ids = generate_conformers(source, n_conformers=5, random_seed=42,
                                                       prune_rms_thresh=.5, num_threads=1)
                if AllChem.MMFFHasAllMoleculeParams(legacy_mol):
                    method = 'MMFF'; results = AllChem.MMFFOptimizeMoleculeConfs(legacy_mol, maxIters=200, numThreads=0)
                elif AllChem.UFFHasAllMoleculeParams(legacy_mol):
                    method = 'UFF'; results = AllChem.UFFOptimizeMoleculeConfs(legacy_mol, maxIters=200, numThreads=0)
                else:
                    method = None; results = []
                eligible = [r for r in results if int(r[0]) == 0 and np.isfinite(r[1])]
                selected = get_lowest_energy_conformer(ids, results) if eligible else ids[0]
                output = prepare_3d_molecule(source)
                self.assertIsNone(output['failure'])
                self.assertEqual(output['conf_id'], selected)
                self.assertEqual(output['force_field'], method if eligible else None)
                self.assertEqual(output['force_field_attempted'], method)
                self.assertEqual(output['energy'], float(results[ids.index(selected)][1]) if eligible else None)
                self.assertEqual(output['mol'].GetNumAtoms(), legacy_mol.GetNumAtoms())
                np.testing.assert_allclose(output['mol'].GetConformer(selected).GetPositions(),
                    legacy_mol.GetConformer(selected).GetPositions(), rtol=0, atol=1e-8)
                restored = pickle.loads(pickle.dumps(output))
                self.assertEqual(restored['mol'].GetNumConformers(), 1)
                self.assertEqual(restored['mol'].GetConformer().GetId(), selected)


if __name__ == '__main__':
    unittest.main()
