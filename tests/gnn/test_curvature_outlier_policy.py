"""Regression tests for T14.1 train-only curvature outlier masking."""
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from src.gnn.config import (
    AtomicFeaturesConfig, GNNConfig, GraphConfig, NormalizationConfig,
    get_experiment_id,
)
from src.gnn.density_features import get_density_feature_names
from src.gnn.normalizer import GraphFeatureNormalizer


def _configuration(policy="train_quantile_mask", quantile=0.999):
    return GNNConfig(
        graph=GraphConfig(include_bond_features=False, include_distance=False, include_rbf=False),
        atomic_features=AtomicFeaturesConfig(
            include_formal_charge=False, include_heavy_atom_degree=False,
            include_attached_hydrogens=False, include_atomic_mass=False,
            include_aromaticity=False, include_ring_membership=False,
            include_hybridization=False, include_chirality=False, include_cip=False,
            density_enabled=True, curvature_enabled=True,
            density_elements=("C",), dg_kernel_configs=((2.0, 1.3),),
        ),
        normalization=NormalizationConfig(policy, quantile),
    )


def _graph(config, h_values, k_values=None):
    h_values = np.asarray(h_values, dtype=np.float64)
    k_values = h_values if k_values is None else np.asarray(k_values, dtype=np.float64)
    names = get_density_feature_names(config.atomic_features)
    x_dg = np.zeros((len(h_values), len(names)), dtype=np.float64)
    for i, name in enumerate(names):
        if name.startswith("rho_"):
            x_dg[:, i] = 3.0
        elif name.startswith("curvature_valid_"):
            x_dg[:, i] = 1.0
        elif name.startswith("H_"):
            x_dg[:, i] = h_values
        elif name.startswith("K_"):
            x_dg[:, i] = k_values
        elif name.startswith("kappa_min_"):
            x_dg[:, i] = h_values - 1
        elif name.startswith("kappa_max_"):
            x_dg[:, i] = h_values + 1
    return SimpleNamespace(
        x_chem=np.empty((len(h_values), 0)),
        x_dg=x_dg, x=x_dg.copy(), edge_attr=np.empty((len(h_values), 0)),
        normalization_state="raw",
    )


class CurvatureOutlierTests(unittest.TestCase):
    def test_hash_compatibility_and_roundtrip(self):
        default = GNNConfig()
        self.assertNotIn("normalization", default.to_dict())
        old = default.to_dict()
        self.assertEqual(GNNConfig.from_dict(old), default)
        self.assertEqual(default.to_json(indent=None),
                         json.dumps(old, sort_keys=True, allow_nan=False))
        configured = replace(default, normalization=NormalizationConfig(
            "train_quantile_mask", 0.999))
        self.assertEqual(default.graph_config_id, configured.graph_config_id)
        self.assertNotEqual(get_experiment_id(default), get_experiment_id(configured))
        self.assertEqual(GNNConfig.from_json(configured.to_json()), configured)
        different_q = replace(configured, normalization=NormalizationConfig(
            "train_quantile_mask", 0.995))
        self.assertNotEqual(get_experiment_id(configured), get_experiment_id(different_q))
        self.assertEqual(configured.graph_config_id, different_q.graph_config_id)

    def test_invalid_config(self):
        for policy, q in [("unknown", 0.999), ("train_quantile_mask", 1.0),
                          ("train_quantile_mask", float("nan")),
                          ("train_quantile_mask", 0), ("none", True)]:
            with self.subTest(policy=policy, q=q), self.assertRaises(ValueError):
                NormalizationConfig(policy, q)

    def test_train_quantile_filter_masks_all_four_and_does_not_mutate_raw(self):
        config = _configuration()
        train = _graph(config, [1] * 199 + [1000])
        val = _graph(config, [4000, 2])
        train_original = train.x_dg.copy()
        val_original = val.x_dg.copy()
        normalizer = GraphFeatureNormalizer.from_config(config).fit([train])
        names = get_density_feature_names(config.atomic_features)
        mask_name = next(n for n in names if n.startswith("curvature_valid_") and "from_C_" in n)
        suffix = mask_name[len("curvature_valid_"):]
        hidx = names.index("H_" + suffix)
        kidx = names.index("K_" + suffix)
        midx = names.index(mask_name)
        hstat = normalizer.statistics["x_dg"]
        hstatidx = hstat.columns.index("H_" + suffix)
        self.assertEqual(int(hstat.count[hstatidx]) if isinstance(hstat.count, np.ndarray)
                         else hstat.count, 199)
        self.assertEqual(hstat.mean[hstatidx], 1)
        self.assertLess(normalizer.outlier_thresholds[mask_name][0], 1000)
        masked_train = normalizer.transform_graph(train)
        masked_val = normalizer.transform_graph(val)
        self.assertEqual(masked_train.x_dg[-1, midx], 0)
        self.assertEqual(masked_val.x_dg[0, midx], 0)
        for prefix in ("H_", "K_", "kappa_min_", "kappa_max_"):
            idx = names.index(prefix + suffix)
            self.assertEqual(masked_train.x_dg[-1, idx], 0)
            self.assertEqual(masked_val.x_dg[0, idx], 0)
        self.assertEqual(masked_train.x_dg[0, midx], 1)
        self.assertEqual(masked_val.x_dg[1, midx], 1)
        self.assertEqual(masked_val.x_dg[1, hidx], 1)
        # Other channels have no outliers and must retain their valid masks.
        other_mask = next(n for n in names if n.startswith("curvature_valid_") and "from_Other_" in n)
        self.assertEqual(masked_train.x_dg[-1, names.index(other_mask)], 0)
        np.testing.assert_array_equal(train.x_dg, train_original)
        np.testing.assert_array_equal(val.x_dg, val_original)
        np.testing.assert_allclose(masked_val.x, masked_val.x_dg)

    def test_sparse_channel_does_not_filter(self):
        config = _configuration()
        graph = _graph(config, [1.0] * 20 + [1000.0])
        normalizer = GraphFeatureNormalizer.from_config(config).fit([graph])
        transformed = normalizer.transform_graph(graph)
        names = get_density_feature_names(config.atomic_features)
        for name in names:
            if name.startswith("curvature_valid_"):
                self.assertEqual(transformed.x_dg[-1, names.index(name)], 1)

    def test_serialized_policy_and_thresholds_validate(self):
        config = _configuration()
        graph = _graph(config, [1.0] * 199 + [1000.0])
        fitted = GraphFeatureNormalizer.from_config(config).fit([graph])
        payload = fitted.to_dict()
        self.assertEqual(payload["format_version"], 2)
        restored = GraphFeatureNormalizer.from_dict(config, payload)
        np.testing.assert_array_equal(
            restored.transform_graph(graph).x_dg,
            fitted.transform_graph(graph).x_dg)
        changed = _configuration(quantile=0.995)
        with self.assertRaisesRegex(ValueError, "quantile"):
            GraphFeatureNormalizer.from_dict(changed, payload)
        altered = json.loads(json.dumps(payload))
        altered["curvature_outlier_thresholds"].pop(next(iter(
            altered["curvature_outlier_thresholds"])))
        with self.assertRaisesRegex(ValueError, "thresholds mismatch"):
            GraphFeatureNormalizer.from_dict(config, altered)
        with self.assertRaisesRegex(ValueError, "format version"):
            GraphFeatureNormalizer.from_dict(GNNConfig(), payload)

    def test_legacy_normalizer_is_still_v1(self):
        config = _configuration(policy="none")
        graph = _graph(config, [1, 2, 1000])
        normalizer = GraphFeatureNormalizer.from_config(config).fit([graph])
        self.assertEqual(normalizer.to_dict()["format_version"], 1)
        self.assertNotIn("curvature_outlier_thresholds", normalizer.to_dict())
        restored = GraphFeatureNormalizer.from_dict(config, normalizer.to_dict())
        np.testing.assert_allclose(restored.transform_graph(graph).x_dg,
                                   normalizer.transform_graph(graph).x_dg)


if __name__ == "__main__":
    unittest.main()
