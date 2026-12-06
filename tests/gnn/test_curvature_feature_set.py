"""T15.1: only rho, H, K and validity masks reach the G7-C-HK model."""
from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace
import unittest

import numpy as np

from src.gnn.config import AtomicFeaturesConfig, GNNConfig, NormalizationConfig, get_experiment_id
from src.gnn.density_features import get_density_feature_names
from src.gnn.normalizer import (
    GraphFeatureNormalizer, _get_full_feature_columns,
    get_model_dg_feature_names, get_scalable_feature_columns,
)


def make_config(feature_set="hk", outlier_policy="none"):
    return GNNConfig(
        atomic_features=AtomicFeaturesConfig(
            density_enabled=True, curvature_enabled=True, dg_kernel="lorentz",
            dg_kernel_configs=((2.0, 1.3),), density_types=("number",),
            density_transform="identity",
        ),
        normalization=NormalizationConfig(
            curvature_feature_set=feature_set,
            curvature_outlier_policy=outlier_policy,
        ),
    )


def make_graph(config, n=3, outlier=False):
    """Raw cached six-column-per-channel layout, including principal curvatures."""
    schemas = _get_full_feature_columns(config)
    names = schemas["x_dg"]
    chem = np.arange(n * len(schemas["x_chem"]), dtype=float).reshape(
        n, len(schemas["x_chem"])
    )
    dg = np.zeros((n, len(names)), dtype=float)
    for i, name in enumerate(names):
        source_offset = (i // 6) * 0.1
        if name.startswith("rho_"):
            dg[:, i] = 4 + source_offset + np.arange(n)
        elif name.startswith("H_"):
            dg[:, i] = 1 + source_offset + np.arange(n)
        elif name.startswith("K_"):
            dg[:, i] = 2 + source_offset + np.arange(n)
        elif name.startswith("kappa_min_"):
            dg[:, i] = -1 + source_offset + np.arange(n)
        elif name.startswith("kappa_max_"):
            dg[:, i] = 3 + source_offset + np.arange(n)
        elif name.startswith("curvature_valid_"):
            dg[:, i] = 1
    # Deliberately invalidate an atom in the C-source channel.
    c_mask = next(name for name in names
                  if name.startswith("curvature_valid_") and "_from_C_" in name)
    suffix = c_mask[len("curvature_valid_"):]
    dg[0, names.index(c_mask)] = 0
    for prefix in ("H_", "K_", "kappa_min_", "kappa_max_"):
        dg[0, names.index(prefix + suffix)] = 0
    if outlier:
        for i, name in enumerate(names):
            if name.startswith(("H_", "K_")):
                dg[-1, i] = 1e9
    edge = np.arange(len(schemas["edge_attr"]) * 2, dtype=float).reshape(
        2, len(schemas["edge_attr"])
    )
    return SimpleNamespace(
        x_chem=chem, x_dg=dg, x=np.concatenate((chem, dg), axis=1),
        edge_attr=edge, normalization_state="raw",
    )


class HKFeatureSetTests(unittest.TestCase):
    def test_exact_feature_schema_and_graph_cache_invariance(self):
        hk = make_config()
        full = make_config("all")
        raw = get_density_feature_names(hk.atomic_features)
        model_names = get_model_dg_feature_names(hk)
        self.assertEqual(len(raw), 72)
        self.assertEqual(len(model_names), 48)
        self.assertEqual(len(get_model_dg_feature_names(full)), 72)
        self.assertEqual(
            model_names,
            tuple(name for name in raw
                  if not name.startswith(("kappa_min_", "kappa_max_")))
        )
        self.assertEqual(len(get_scalable_feature_columns(hk)["x_dg"]), 36)
        self.assertEqual(hk.graph_config_id, full.graph_config_id)
        # Reuse the previously audited G7-C Lorentz (2.0, 1.3) cache.
        self.assertEqual(
            hk.graph_config_id,
            "cd4cbe8d92ab3f361ddcd9397b4d10e00a5a9a358f18d968b28e0db7ef1bbd2f",
        )
        self.assertNotEqual(get_experiment_id(hk), get_experiment_id(full))
        self.assertEqual(hk.g7_variant, "G7-C")
        self.assertEqual(GNNConfig.from_dict(hk.to_dict()), hk)

    def test_previous_unfiltered_and_filtered_ids_are_preserved(self):
        full = make_config("all", "none")
        original = full.to_dict()
        self.assertNotIn("normalization", original)
        self.assertEqual(GNNConfig.from_json(full.to_json()), full)
        self.assertEqual(
            get_experiment_id(full),
            "gnn-g7-c-" + hashlib.sha256(
                json.dumps(original, sort_keys=True, allow_nan=False).encode("utf-8")
            ).hexdigest(),
        )
        filtered = make_config("all", "train_quantile_mask")
        old_filtered_payload = filtered.to_dict()
        self.assertEqual(
            old_filtered_payload["normalization"],
            {"curvature_outlier_policy": "train_quantile_mask",
             "curvature_outlier_quantile": 0.999},
        )
        self.assertEqual(GNNConfig.from_dict(old_filtered_payload), filtered)
        self.assertEqual(filtered.graph_config_id, full.graph_config_id)
        self.assertNotEqual(get_experiment_id(make_config("hk", "train_quantile_mask")),
                            get_experiment_id(filtered))

    def test_bad_feature_set_or_without_curvature_rejected(self):
        for val in ("unknown", "", 4, None):
            with self.subTest(value=val), self.assertRaises(ValueError):
                NormalizationConfig(curvature_feature_set=val)
        with self.assertRaisesRegex(ValueError, "requires curvature_enabled"):
            GNNConfig(normalization=NormalizationConfig(curvature_feature_set="hk"))

    def test_normalization_projects_to_68_features_and_preserves_input(self):
        config = make_config()
        graph = make_graph(config)
        original_dg = graph.x_dg.copy()
        original_x = graph.x.copy()
        norm = GraphFeatureNormalizer.from_config(config).fit([graph])
        self.assertFalse(any(n.startswith(("kappa_min_", "kappa_max_"))
                             for n in norm.statistics["x_dg"].columns))
        transformed = norm.transform_graph(graph)
        self.assertEqual(graph.x_dg.shape, (3, 72))
        self.assertEqual(transformed.x_dg.shape, (3, 48))
        self.assertEqual(transformed.x_chem.shape, (3, 20))
        self.assertEqual(transformed.x.shape, (3, 68))
        np.testing.assert_array_equal(transformed.x[:, :20], transformed.x_chem)
        np.testing.assert_array_equal(transformed.x[:, 20:], transformed.x_dg)
        np.testing.assert_array_equal(graph.x_dg, original_dg)
        np.testing.assert_array_equal(graph.x, original_x)
        self.assertEqual(graph.normalization_state, "raw")
        self.assertEqual(transformed.normalization_state, "normalized")
        self.assertEqual(transformed.edge_attr.shape, graph.edge_attr.shape)
        full_names = get_density_feature_names(config.atomic_features)
        out_names = get_model_dg_feature_names(config)
        mask = next(n for n in out_names if n.startswith("curvature_valid_") and "_from_C_" in n)
        suffix = mask[len("curvature_valid_"):]
        self.assertEqual(transformed.x_dg[0, out_names.index(mask)], 0)
        self.assertEqual(transformed.x_dg[0, out_names.index("H_" + suffix)], 0)
        self.assertEqual(transformed.x_dg[0, out_names.index("K_" + suffix)], 0)
        self.assertEqual(transformed.x_dg[2, out_names.index(mask)], 1)
        # Ordering and selected channels match the raw schema exactly.
        for channel in [n for n in full_names if n.startswith("rho_")]:
            idx = out_names.index(channel)
            self.assertAlmostEqual(transformed.x_dg[1, idx], 0, places=6)

    def test_hk_roundtrip_and_reject_wrong_feature_set(self):
        config = make_config()
        graph = make_graph(config)
        norm = GraphFeatureNormalizer.from_config(config).fit([graph])
        payload = norm.to_dict()
        self.assertEqual(payload["format_version"], 3)
        self.assertEqual(payload["normalization_config"]["feature_set"], "hk")
        restored = GraphFeatureNormalizer.from_dict(config, json.loads(json.dumps(payload)))
        np.testing.assert_allclose(
            restored.transform_graph(graph).x,
            norm.transform_graph(graph).x,
        )
        with self.assertRaisesRegex(ValueError, "format version"):
            GraphFeatureNormalizer.from_dict(make_config("all"), payload)
        damaged = json.loads(json.dumps(payload))
        damaged["normalization_config"]["feature_set"] = "all"
        with self.assertRaisesRegex(ValueError, "feature set"):
            GraphFeatureNormalizer.from_dict(config, damaged)

    def test_validation_does_not_change_train_statistics(self):
        config = make_config()
        train = make_graph(config, n=3)
        val = make_graph(config, n=3)
        for i, name in enumerate(get_density_feature_names(config.atomic_features)):
            if name.startswith(("H_", "K_")):
                val.x_dg[:, i] += 1000000
        norm = GraphFeatureNormalizer.from_config(config).fit([train])
        before = json.dumps(norm.to_dict(), sort_keys=True)
        transformed = norm.transform_graph(val)
        self.assertEqual(json.dumps(norm.to_dict(), sort_keys=True), before)
        self.assertEqual(transformed.x.shape, (3, 68))
        self.assertGreater(float(np.max(transformed.x_dg)), 1000)

    def test_hk_can_coexist_with_optional_outlier_filter(self):
        config = make_config("hk", "train_quantile_mask")
        graph = make_graph(config, n=200, outlier=True)
        norm = GraphFeatureNormalizer.from_config(config).fit([graph])
        self.assertEqual(norm.to_dict()["format_version"], 3)
        transformed = norm.transform_graph(graph)
        self.assertEqual(transformed.x_dg.shape[1], 48)
        names = get_model_dg_feature_names(config)
        for mask in (n for n in names if n.startswith("curvature_valid_")):
            self.assertEqual(transformed.x_dg[-1, names.index(mask)], 0)
        restored = GraphFeatureNormalizer.from_dict(config, norm.to_dict())
        np.testing.assert_array_equal(
            restored.transform_graph(graph).x_dg, transformed.x_dg)


if __name__ == "__main__":
    unittest.main()
