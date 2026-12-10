"""T16.2 source selection, persisted normalizer and torch training smoke."""
from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np

from src.gnn.config import GNNConfig, NormalizationConfig
from src.gnn.normalizer import GraphFeatureNormalizer, get_model_dg_feature_names
from test_curvature_feature_set import make_config, make_graph


class CurvatureSourceSelectionTests(unittest.TestCase):
    def config(self, features, sources=None, policy="none"):
        return replace(make_config("all"), normalization=NormalizationConfig(
            dg_features=features, curvature_source_elements=sources,
            curvature_outlier_policy=policy))

    def test_expected_dimensions_and_masks(self):
        chno = ("C", "H", "N", "O")
        cases = ((('rho', 'H', 'K'), None, 48, 68),
                 (('rho', 'H', 'K'), chno, 24, 44),
                 (('rho', 'H'), chno, 20, 40),
                 (('rho', 'K'), chno, 20, 40),
                 (('rho', 'H', 'K'), ('N', 'O'), 18, 38))
        for features, sources, dg_size, node_size in cases:
            with self.subTest(features=features, sources=sources):
                config = self.config(features, sources)
                graph = make_graph(config)
                norm = GraphFeatureNormalizer.from_config(config).fit([graph])
                names = get_model_dg_feature_names(config)
                transformed = norm.transform_graph(graph)
                self.assertEqual((transformed.x_dg.shape[1], transformed.x.shape[1]), (dg_size, node_size))
                self.assertEqual(sum(name.startswith('rho_') for name in names), 12)
                self.assertEqual(sum(name.startswith('curvature_valid_') for name in names),
                                 12 if sources is None else len(sources))
                full = get_model_dg_feature_names(self.config(features))
                self.assertTrue(all(any('_from_' + source + '_' in name for source in sources)
                                    for name in names if not name.startswith('rho_')) if sources else True)
                self.assertEqual(names, tuple(n for n in full if n.startswith('rho_') or sources is None
                                              or any('_from_' + source + '_' in n for source in sources)))
                restored = GraphFeatureNormalizer.from_dict(GNNConfig.from_dict(config.to_dict()), norm.to_dict())
                np.testing.assert_array_equal(restored.transform_graph(graph).x_dg, transformed.x_dg)
                self.assertEqual(graph.x_dg.shape[1], 72)

    def test_compatibility_with_all_feature_subsets(self):
        feature_names = ('rho', 'H', 'K', 'kmin', 'kmax')
        for n in range(6):
            for choice in combinations(feature_names, n):
                config = self.config(choice, ('C', 'H'))
                names = get_model_dg_feature_names(config)
                self.assertEqual(sum(name.startswith('rho_') for name in names), 12 if 'rho' in choice else 0)
                curvatures = sum(feature != 'rho' for feature in choice)
                self.assertEqual(len(names), (12 if 'rho' in choice else 0) + (2 * (curvatures + 1) if curvatures else 0))
                graph = make_graph(config)
                norm = GraphFeatureNormalizer.from_config(config).fit([graph])
                self.assertEqual(norm.transform_graph(graph).x_dg.shape[1], len(names))
                GraphFeatureNormalizer.from_dict(config, norm.to_dict())

    def test_discarded_curvature_is_not_fitted_including_outliers(self):
        for policy in ('none', 'train_quantile_mask'):
            config = self.config(('rho', 'H', 'K'), ('C', 'H'), policy)
            graph = make_graph(config, n=120)
            raw_names = get_model_dg_feature_names(make_config('all'))
            for i, name in enumerate(raw_names):
                if name.startswith(('H_', 'K_', 'kappa_min_', 'kappa_max_')) and '_from_O_' in name:
                    graph.x_dg[:, i] = np.nan
            norm = GraphFeatureNormalizer.from_config(config).fit([graph])
            self.assertTrue(np.isfinite(norm.transform_graph(graph).x_dg).all())
            self.assertTrue(all('_from_O_' not in name for name in norm.columns['x_dg']
                                if not name.startswith('rho_')))
            self.assertTrue(all('_from_O_' not in mask for mask in norm.outlier_thresholds))
            GraphFeatureNormalizer.from_dict(config, norm.to_dict())

    def test_retained_values_and_masks_match_full_view(self):
        features = ('rho', 'H', 'K')
        full = self.config(features)
        subset = self.config(features, ('N', 'O'))
        train = make_graph(full)
        validation = make_graph(full, n=4)
        full_norm = GraphFeatureNormalizer.from_config(full).fit([train])
        subset_norm = GraphFeatureNormalizer.from_config(subset).fit([train])
        full_names = get_model_dg_feature_names(full)
        selected_names = get_model_dg_feature_names(subset)
        for graph in (train, validation):
            expected = full_norm.transform_graph(graph).x_dg[:,
                [full_names.index(name) for name in selected_names]]
            np.testing.assert_allclose(subset_norm.transform_graph(graph).x_dg, expected)
        with self.assertRaises(ValueError):
            GraphFeatureNormalizer.from_dict(full, subset_norm.to_dict())

    def test_multiple_kernels_density_types_and_other_channel(self):
        config = self.config(('rho', 'H', 'K'), ('C', 'Other'))
        config = replace(config, atomic_features=replace(config.atomic_features,
            density_types=('number', 'charge'), dg_kernel_configs=((2.0, 1.3), (3.0, 1.7))))
        names = get_model_dg_feature_names(config)
        self.assertEqual(len([name for name in names if name.startswith('rho_')]), 48)
        self.assertEqual(len([name for name in names if name.startswith('curvature_valid_')]), 8)
        self.assertEqual(len(names), 72)
        self.assertTrue(all('_from_C_' in name or '_from_Other_' in name
                            for name in names if not name.startswith('rho_')))

    def test_training_and_evaluation_smoke(self):
        import torch
        from torch_geometric.data import Data
        from src.models.gnn import MolecularGNN

        for sources in (None, ('C', 'H', 'N', 'O'), ('N', 'O'), ()):
            config = self.config(('rho', 'H', 'K'), sources)
            train = make_graph(config)
            validation = make_graph(config)
            norm = GraphFeatureNormalizer.from_config(config).fit([train])
            restored = GraphFeatureNormalizer.from_dict(GNNConfig.from_dict(config.to_dict()), norm.to_dict())
            def as_data(graph):
                transformed = restored.transform_graph(graph)
                return Data(z=torch.tensor([6, 6, 8]),
                    x=torch.tensor(transformed.x, dtype=torch.float32),
                    edge_index=torch.tensor([[0, 1], [1, 0]]),
                    edge_attr=torch.tensor(transformed.edge_attr, dtype=torch.float32))
            model = MolecularGNN.from_config(config, edge_dim=train.edge_attr.shape[1])
            model.train()
            loss = (model(as_data(train)) - 1).square().mean()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                prediction = model(as_data(validation))
            self.assertTrue(torch.isfinite(loss).item())
            self.assertTrue(torch.isfinite(prediction).all().item())


if __name__ == '__main__':
    unittest.main()
