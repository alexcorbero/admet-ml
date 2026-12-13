"""T16.2: parity and integration for graphs without experimental targets."""
import tempfile
import unittest
from pathlib import Path

import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Batch

from src.gnn.config import AtomicFeaturesConfig, GNNConfig, NormalizationConfig, get_experiment_id
from src.gnn.dataset import build_graph_dataset, build_graph_dataset_with_report, save_graph_dataset
from src.gnn.density_features import get_density_feature_names
from src.gnn.graph_builder import build_graph, get_graph_feature_names
from src.gnn.normalizer import GraphFeatureNormalizer, get_model_dg_feature_names
from src.models.gnn import MolecularGNN


class UnlabeledGraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mol = Chem.AddHs(Chem.MolFromSmiles('CCNCCO'))
        if AllChem.EmbedMolecule(cls.mol, randomSeed=42) != 0:
            raise RuntimeError('RDKit embedding failed for test molecule')
        cls.configs = (
            GNNConfig(),
            GNNConfig(atomic_features=AtomicFeaturesConfig(density_enabled=True)),
            GNNConfig(
                atomic_features=AtomicFeaturesConfig(density_enabled=True, curvature_enabled=True,
                    dg_kernel='lorentz', dg_kernel_configs=((2.0, 1.3),), density_types=('number',)),
                normalization=NormalizationConfig(dg_features=('rho', 'K'),
                    curvature_source_elements=('C', 'H', 'N', 'O')),
            ),
        )

    def test_feature_parity_and_integration_for_a_b_c(self):
        for config in self.configs:
            with self.subTest(variant=config.g7_variant):
                graph_id, experiment_id = config.graph_config_id, get_experiment_id(config)
                labeled = build_graph(self.mol, 0, config, y=-2.35)
                unlabeled = build_graph(self.mol, 0, config)
                self.assertIn('y', labeled)
                self.assertNotIn('y', unlabeled)
                self.assertEqual(labeled.y.shape, (1,))
                self.assertEqual(labeled.y.dtype, torch.float32)
                self.assertTrue(torch.isfinite(labeled.y).all())
                for name in ('z', 'x', 'x_chem', 'x_dg', 'pos', 'edge_index', 'edge_attr'):
                    self.assertTrue(torch.equal(getattr(labeled, name), getattr(unlabeled, name)), name)
                schema = get_graph_feature_names(config)
                self.assertEqual(len(schema['x']), unlabeled.x.shape[1])
                self.assertEqual(len(schema['x_dg']), unlabeled.x_dg.shape[1])
                self.assertEqual((config.graph_config_id, get_experiment_id(config)), (graph_id, experiment_id))

                # Synthetic training fixture activates raw validity masks so even
                # sparse/absent source channels have fit observations; the tested
                # graph remains the unmodified RDKit graph.
                train = labeled.clone()
                for i, name in enumerate(get_density_feature_names(config.atomic_features)):
                    if name.startswith('curvature_valid_'):
                        train.x_dg[:, i] = 1
                normalizer = GraphFeatureNormalizer.from_config(config).fit([train])
                before = normalizer.to_dict()
                normalized = normalizer.transform_graph(unlabeled)
                normalized_labeled = normalizer.transform_graph(labeled)
                self.assertEqual(before, normalizer.to_dict())
                self.assertNotIn('y', normalized)
                self.assertEqual(normalized.x_dg.shape[1], len(get_model_dg_feature_names(config)))
                for name in ('z', 'x', 'x_chem', 'x_dg', 'pos', 'edge_index', 'edge_attr'):
                    self.assertTrue(torch.equal(getattr(normalized_labeled, name), getattr(normalized, name)), name)
                batch = Batch.from_data_list([normalized, normalizer.transform_graph(unlabeled)])
                self.assertNotIn('y', batch)
                self.assertEqual(batch.num_graphs, 2)
                model = MolecularGNN.from_config(config, edge_dim=normalized.edge_attr.shape[1])
                model.eval()
                with torch.no_grad():
                    prediction = model(batch)
                self.assertEqual(prediction.numel(), 2)
                self.assertTrue(torch.isfinite(prediction).all())

    def test_invalid_supervised_targets(self):
        config = self.configs[0]
        for invalid in (None, float('nan'), float('inf'), -float('inf'), [1.0]):
            with self.subTest(invalid=invalid):
                with self.assertRaises((ValueError, TypeError, RuntimeError)):
                    build_graph(self.mol, 0, config, y=invalid)
        base = {'mol': self.mol, 'conf_id': 0, 'smiles': 'CCNCCO', 'mol_id': 'a'}
        for record in (base, {**base, 'y': None}, {**base, 'y': float('nan')}):
            with self.assertRaises((ValueError, TypeError, RuntimeError)):
                build_graph_dataset([record], config)
            report = build_graph_dataset_with_report([record], config)
            self.assertEqual(len(report.graphs), 0)
            self.assertEqual(len(report.failures), 1)

    def test_unlabeled_datasets_and_report(self):
        config = self.configs[0]
        records = [{'mol': self.mol, 'conf_id': 0},
                   {'mol': self.mol, 'conf_id': 0, 'y': float('nan'), 'mol_id': 'optional', 'smiles': 'CCNCCO'}]
        graphs = build_graph_dataset(records, config, target_key=None)
        self.assertEqual(len(graphs), 2)
        self.assertTrue(all('y' not in graph for graph in graphs))
        report = build_graph_dataset_with_report(records + [{'mol': self.mol}], config, target_key=None)
        self.assertEqual((len(report.graphs), len(report.successes), len(report.failures)), (2, 2, 1))
        self.assertEqual(report.failures[0].record_index, 2)
        self.assertIsNone(report.successes[0].mol_id)
        self.assertEqual(report.successes[1].mol_id, 'optional')
        self.assertEqual(report.graphs[1].mol_id, 'optional')
        with self.assertRaises(ValueError):
            build_graph_dataset(records, config)

    def test_reject_unlabeled_aqsoldb_cache_without_writing(self):
        graph = build_graph(self.mol, 0, self.configs[0])
        with tempfile.TemporaryDirectory() as directory:
            cases = (
                (Path(directory) / 'aqsoldb' / 'graphs.pt', {'raw_graphs': True}),
                (Path(directory) / 'by-dataset.pt', {'raw_graphs': True, 'dataset': 'Solubility_AqSolDB'}),
                (Path(directory) / 'by-policy.pt', {'raw_graphs': True, 'row_id_policy': 'tdc_train_val_then_test_v1'}),
            )
            for target, metadata in cases:
                with self.subTest(target=target):
                    with self.assertRaisesRegex(ValueError, 'require a target'):
                        save_graph_dataset([graph], str(target), metadata=metadata)
                    self.assertFalse(target.exists())



if __name__ == '__main__':
    unittest.main()
