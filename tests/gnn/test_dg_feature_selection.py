"""T16.1: arbitrary G7-C model inputs and historical compatibility."""
from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np

from src.gnn.config import GNNConfig, NormalizationConfig, get_experiment_id
from src.gnn.normalizer import GraphFeatureNormalizer, get_model_dg_feature_names
from test_curvature_feature_set import make_config, make_graph


class DGSelectionTests(unittest.TestCase):
    def test_all_subsets_and_roundtrip(self):
        base = make_config("all")
        graph = make_graph(base)
        full = GraphFeatureNormalizer.from_config(base).fit([graph]).transform_graph(graph)
        raw_names = get_model_dg_feature_names(base)
        features = ("rho", "H", "K", "kmin", "kmax")
        prefixes = dict(zip(features, ("rho_", "H_", "K_", "kappa_min_", "kappa_max_")))
        ids = set()
        for size in range(6):
            for choice in combinations(features, size):
                config = replace(base, normalization=NormalizationConfig(dg_features=choice))
                names = get_model_dg_feature_names(config)
                expected = tuple(name for name in raw_names if
                    name.startswith(tuple(prefixes[v] for v in choice)) or
                    (any(v != "rho" for v in choice) and name.startswith("curvature_valid_")))
                self.assertEqual(names, expected)
                self.assertEqual(config.graph_config_id, base.graph_config_id)
                ids.add(get_experiment_id(config))
                self.assertEqual(GNNConfig.from_dict(config.to_dict()), config)
                normalizer = GraphFeatureNormalizer.from_config(config).fit([graph])
                restored = GraphFeatureNormalizer.from_dict(config, normalizer.to_dict())
                output = restored.transform_graph(graph)
                self.assertEqual(output.x_dg.shape[1], len(names))
                self.assertEqual(output.x.shape[1], output.x_chem.shape[1] + len(names))
                np.testing.assert_array_equal(output.x_chem, full.x_chem)
                np.testing.assert_allclose(output.x_dg, full.x_dg[:, [raw_names.index(n) for n in names]])
        self.assertEqual(len(ids), 32)
        self.assertEqual(graph.normalization_state, "raw")
        self.assertEqual(graph.x_dg.shape[1], len(raw_names))

    def test_legacy_and_invalid_selections(self):
        base = make_config("all")
        complete = replace(base, normalization=NormalizationConfig(dg_features=("kmax", "H", "rho", "kmin", "K")))
        hk = replace(base, normalization=NormalizationConfig(dg_features=("rho", "H", "K")))
        self.assertEqual(complete.to_dict(), base.to_dict())
        self.assertEqual(hk.to_dict(), make_config("hk").to_dict())
        self.assertEqual(get_experiment_id(hk), get_experiment_id(make_config("hk")))
        for invalid in (("rho", "rho"), ("other",), "rho"):
            with self.assertRaises(ValueError):
                NormalizationConfig(dg_features=invalid)
        with self.assertRaises(ValueError):
            NormalizationConfig(curvature_feature_set="hk", dg_features=("H",))

    def test_discarded_invalid_columns_do_not_affect_fit(self):
        base = make_config("all")
        graph = make_graph(base)
        names = get_model_dg_feature_names(base)
        graph.x_dg[:, [i for i, n in enumerate(names) if n.startswith("kappa_min_")]] = np.nan
        config = replace(base, normalization=NormalizationConfig(dg_features=("rho", "H")))
        output = GraphFeatureNormalizer.from_config(config).fit([graph]).transform_graph(graph)
        self.assertTrue(np.isfinite(output.x_dg).all())

    def test_training_smoke_for_selections(self):
        import torch
        from torch_geometric.data import Data
        from src.models.gnn import MolecularGNN

        base = make_config("all")
        graph = make_graph(base)
        for choice in (("rho",), ("H", "kmax"), (), ("rho", "H", "K", "kmin", "kmax")):
            config = replace(base, normalization=NormalizationConfig(dg_features=choice))
            transformed = GraphFeatureNormalizer.from_config(config).fit([graph]).transform_graph(graph)
            data = Data(
                z=torch.tensor([6, 6, 8], dtype=torch.long),
                x=torch.tensor(transformed.x, dtype=torch.float32),
                edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
                edge_attr=torch.tensor(transformed.edge_attr, dtype=torch.float32),
            )
            model = MolecularGNN.from_config(config, edge_dim=data.edge_attr.shape[1])
            prediction = model(data)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            loss = (prediction - 1).square().mean()
            loss.backward()
            optimizer.step()
            self.assertTrue(torch.isfinite(loss).item())
            self.assertEqual(model.node_encoder.num_node_features, data.x.shape[1])

    def test_filtered_policy_retains_joint_mask(self):
        base = make_config("all", "train_quantile_mask")
        graph = make_graph(base, n=120, outlier=True)
        full_norm = GraphFeatureNormalizer.from_config(base).fit([graph])
        selected = replace(base, normalization=NormalizationConfig(
            curvature_outlier_policy="train_quantile_mask", dg_features=("kmin",)))
        selected_norm = GraphFeatureNormalizer.from_config(selected).fit([graph])
        self.assertEqual(selected_norm.outlier_thresholds, full_norm.outlier_thresholds)
        full = full_norm.transform_graph(graph)
        output = GraphFeatureNormalizer.from_dict(selected, selected_norm.to_dict()).transform_graph(graph)
        full_names = get_model_dg_feature_names(base)
        selected_names = get_model_dg_feature_names(selected)
        np.testing.assert_allclose(output.x_dg, full.x_dg[:, [full_names.index(n) for n in selected_names]])


if __name__ == "__main__":
    unittest.main()
