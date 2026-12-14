"""T17.1: split policy identity without generating any partitions."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from src.gnn.config import (
    AtomicFeaturesConfig, GNNConfig, NormalizationConfig, SplitProtocolConfig,
    get_experiment_id, get_graph_config_id,
)


class SplitProtocolConfigTests(unittest.TestCase):
    def test_historical_serialization_and_ids(self):
        configs = (
            (GNNConfig(), "f0ba9829f964874d9871ad8522d728b6ef285c9a9704a7b7f4ee78056ca853b0"),
            (GNNConfig(atomic_features=AtomicFeaturesConfig(density_enabled=True)),
             "a895e75132bdb58f36cd6bfac434bce494f500f9563d225e176c50da1f3e7161"),
            (GNNConfig(atomic_features=AtomicFeaturesConfig(density_enabled=True, curvature_enabled=True),
                       normalization=NormalizationConfig(dg_features=("rho", "K"),
                           curvature_source_elements=("C", "H", "N", "O"))),
             "58b0fb818ab04318ac7970cc41d4bddcbc2c24122902fa84bdf0bdcda9cbab4d"),
        )
        for config, digest in configs:
            with self.subTest(variant=config.g7_variant):
                historical_json = config.to_json(indent=None)
                self.assertNotIn("split_protocol", json.loads(historical_json))
                restored = GNNConfig.from_json(historical_json)
                self.assertEqual(restored.split_protocol, SplitProtocolConfig())
                self.assertEqual(restored.to_json(indent=None), historical_json)
                self.assertEqual(get_experiment_id(restored, legacy=True), "gnn-" + digest)
                self.assertEqual(get_experiment_id(restored),
                                 "gnn-" + config.g7_variant.lower() + "-" + digest)

    def test_calibrated_roundtrip_and_experiment_identity(self):
        base = GNNConfig()
        split = SplitProtocolConfig(protocol="calibrated_80_10_10", manifest_digest="a" * 64)
        calibrated = replace(base, split_protocol=split)
        payload = calibrated.to_dict()
        self.assertEqual(payload["split_protocol"]["ratios"], [0.8, 0.1, 0.1])
        self.assertEqual(GNNConfig.from_dict(payload), calibrated)
        self.assertEqual(GNNConfig.from_json(calibrated.to_json()), calibrated)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            calibrated.save_json(path)
            self.assertEqual(GNNConfig.load_json(path), calibrated)
        self.assertNotEqual(get_experiment_id(base), get_experiment_id(calibrated))
        other = replace(calibrated, split_protocol=replace(split, manifest_digest="b" * 64))
        self.assertNotEqual(get_experiment_id(calibrated), get_experiment_id(other))
        self.assertEqual(get_graph_config_id(base), get_graph_config_id(calibrated))
        self.assertEqual(get_graph_config_id(other), get_graph_config_id(calibrated))

    def test_invalid_protocol_parameters(self):
        invalid = (
            {"protocol": "other"}, {"protocol": None}, {"version": True},
            {"version": 2}, {"external_seed": 43}, {"external_seed": True},
            {"ratios": (0.7, 0.2, 0.1)}, {"ratios": (float("nan"), 0.1, 0.1)},
            {"ratios": (True, 0.1, 0.1)}, {"internal_ratios": (0.8, 0.2)},
            {"identity_policy": "unknown"}, {"manifest_digest": "a" * 64},
            {"protocol": "calibrated_80_10_10"},
            {"protocol": "calibrated_80_10_10", "manifest_digest": "A" * 64},
            {"protocol": "calibrated_80_10_10", "manifest_digest": "z" * 64},
            {"protocol": "calibrated_80_10_10", "manifest_digest": "a" * 63},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SplitProtocolConfig(**kwargs)

    def test_invalid_serialized_sections_are_rejected(self):
        payload = replace(GNNConfig(), split_protocol=SplitProtocolConfig(
            protocol="calibrated_80_10_10", manifest_digest="a" * 64)).to_dict()
        for key in ("manifest_digest", "identity_policy", "version"):
            invalid = json.loads(json.dumps(payload))
            del invalid["split_protocol"][key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                GNNConfig.from_dict(invalid)
        payload["split_protocol"]["unexpected"] = 1
        with self.assertRaises(ValueError):
            GNNConfig.from_dict(payload)
        with self.assertRaises(ValueError):
            GNNConfig(split_protocol={})


if __name__ == "__main__":
    unittest.main()
