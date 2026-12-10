"""Configuration-only checks; this file has no torch dependency."""
from dataclasses import replace
import unittest

from src.gnn.config import AtomicFeaturesConfig, GNNConfig, NormalizationConfig, get_experiment_id


class CurvatureSourceConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = GNNConfig(atomic_features=AtomicFeaturesConfig(
            density_enabled=True, curvature_enabled=True))

    def config(self, sources, features=("rho", "H", "K")):
        return replace(self.base, normalization=NormalizationConfig(
            dg_features=features, curvature_source_elements=sources))

    def test_roundtrip_order_and_cache_id(self):
        a = self.config(("C", "H", "N", "O"))
        b = self.config(("O", "N", "H", "C"))
        self.assertEqual(a.normalization.curvature_source_elements, ("H", "C", "N", "O"))
        self.assertEqual(a, b)
        self.assertEqual(get_experiment_id(a), get_experiment_id(b))
        self.assertEqual(a.graph_config_id, self.base.graph_config_id)
        self.assertNotEqual(get_experiment_id(a), get_experiment_id(self.config(("N", "O"))))
        self.assertEqual(a, GNNConfig.from_dict(a.to_dict()))
        self.assertEqual(a.to_dict()["normalization"]["curvature_source_elements"], ["H", "C", "N", "O"])

    def test_legacy_defaults_and_full_vocabulary(self):
        channels = (*self.base.atomic_features.density_elements, self.base.atomic_features.other_label)
        for features in (("rho", "H", "K"), ("rho", "H"), ("rho", "H", "K", "kmin", "kmax")):
            historical = self.config(None, features)
            complete = self.config(channels[::-1], features)
            self.assertEqual(historical.to_dict(), complete.to_dict())
            self.assertEqual(get_experiment_id(historical), get_experiment_id(complete))
            self.assertEqual(GNNConfig.from_dict(historical.to_dict()), historical)
        self.assertEqual(self.config(("Other",)).normalization.curvature_source_elements, ("Other",))
        self.assertEqual(self.config(()).normalization.curvature_source_elements, ())

    def test_invalid_and_custom_vocabulary(self):
        for sources in ("C", ("C", "C"), ("Xx",), (1,), ("",)):
            with self.assertRaises(ValueError):
                self.config(sources)
        with self.assertRaises(ValueError):
            GNNConfig(normalization=NormalizationConfig(curvature_source_elements=("C",)))
        custom = replace(self.base, atomic_features=replace(self.base.atomic_features,
            density_elements=("O", "C"), other_label="Rest"))
        custom = replace(custom, normalization=NormalizationConfig(curvature_source_elements=("Rest", "O")))
        self.assertEqual(custom.normalization.curvature_source_elements, ("O", "Rest"))
        with self.assertRaises(ValueError):
            replace(custom, normalization=NormalizationConfig(curvature_source_elements=("H",)))


if __name__ == "__main__":
    unittest.main()
