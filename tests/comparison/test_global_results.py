"""Synthetic, torch-free regression tests for global result adapters."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from src.comparison.global_results import (
    COLUMNS, G7C_ID, SEEDS, aggregate_validation, default_selection, generalization_gap, load_results,
    _gnn, _verify_gnn_config,
)
from src.gnn.config import (
    AtomicFeaturesConfig, GNNConfig, NormalizationConfig, SplitProtocolConfig,
    get_experiment_id,
)


class GlobalComparisonTests(unittest.TestCase):
    def test_empty_sources_and_missing_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, manifest = load_results(directory, default_selection())
            self.assertTrue(rows.empty)
            self.assertEqual(manifest['G7-C']['experiment_id'], G7C_ID)
            self.assertEqual(manifest['G7-A']['status'], 'experiment_not_selected')
            self.assertNotIn('G2', manifest)
            self.assertEqual(manifest['G1']['missing_validation_seeds'], list(SEEDS))
            summary = aggregate_validation(rows)
            self.assertTrue(summary['MAE_mean'].isna().all())
            self.assertTrue(generalization_gap(rows).empty)

    def test_classic_seed_filter_aggregation_and_missing_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); dest = root / 'data/results/aqsoldb'; dest.mkdir(parents=True)
            metrics = []
            for seed in range(5):
                values = {'seed': seed, 'features': 'G0', 'model': 'xgb_model'}
                for prefix in ('train', 'valid'):
                    values.update({f'{prefix}_MAE': seed + (1 if prefix == 'valid' else 0),
                                   f'{prefix}_RMSE': seed + 2, f'{prefix}_R2': .5})
                metrics.append(values)
            pd.DataFrame(metrics).to_csv(dest / 'validation_metrics.csv', index=False)
            pd.DataFrame([{'seed': seed, 'features': 'G0', 'model': 'xgb_model'}
                          for seed in range(5) for _ in range(3)]).to_csv(dest / 'validation_predictions.csv', index=False)
            rows, manifest = load_results(root, default_selection())
            self.assertEqual(set(rows['seed']), set(SEEDS))
            self.assertEqual(len(rows), 8)
            self.assertTrue(rows['coverage'].isna().all())
            self.assertTrue((rows.loc[rows['split'] == 'validation', 'n_samples'] == 3).all())
            summary = aggregate_validation(rows).set_index('representation')
            self.assertAlmostEqual(summary.loc['G0', 'MAE_mean'], 3.5)
            self.assertAlmostEqual(summary.loc['G0', 'MAE_std'], np.std([2, 3, 4, 5], ddof=1))
            self.assertTrue(np.isnan(summary.loc['G0', 'coverage_mean']))
            self.assertTrue((generalization_gap(rows)['gap_MAE'] == 1).all())
            self.assertEqual(manifest['G0']['available_validation_seeds'], list(SEEDS))
            partial = aggregate_validation(rows[rows['seed'] != 4]).set_index('representation')
            self.assertEqual(partial.loc['G0', 'n_seeds'], 3)
            self.assertTrue(np.isnan(partial.loc['G0', 'MAE_mean']))

    def test_g7c_persisted_config_and_metrics(self):
        from src.gnn.config import get_experiment_id
        config = GNNConfig(atomic_features=AtomicFeaturesConfig(
            density_enabled=True, curvature_enabled=True, dg_kernel='lorentz',
            dg_kernel_configs=((2.0, 1.3),), density_types=('number',), density_transform='identity'),
            normalization=NormalizationConfig(dg_features=('rho', 'K'),
                curvature_source_elements=('C', 'H', 'N', 'O')))
        self.assertEqual(get_experiment_id(config), G7C_ID)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics_dir = root / 'data/results/gnn' / G7C_ID
            metrics_dir.mkdir(parents=True)
            records = []
            for seed in SEEDS:
                cfg_dir = root / 'data/models/gnn' / G7C_ID / str(seed)
                cfg_dir.mkdir(parents=True)
                (cfg_dir / 'config.json').write_text(config.to_json())
                for split in ('train', 'validation'):
                    records.append({'variant': G7C_ID, 'seed': seed, 'split': split,
                        'MAE': 1.0, 'RMSE': 1.2, 'R2': .5, 'coverage': .9, 'n_samples': 10})
            pd.DataFrame(records).to_csv(metrics_dir / 'metrics.csv', index=False)
            rows, manifest = load_results(root, default_selection())
            self.assertEqual(len(rows), 8)
            self.assertEqual(manifest['G7-C']['available_validation_seeds'], list(SEEDS))
            self.assertEqual(manifest['G7-C']['seed_configs'][1]['graph_config_id'], config.graph_config_id)
            self.assertEqual(aggregate_validation(rows).set_index('representation').loc['G7-C', 'MAE_mean'], 1.0)
            records[0]['variant'] = 'another'
            pd.DataFrame(records).to_csv(metrics_dir / 'metrics.csv', index=False)
            with self.assertRaises(ValueError):
                load_results(root, default_selection())

    def test_global_comparison_rejects_calibrated_config(self):
        config = GNNConfig(split_protocol=SplitProtocolConfig(
            protocol="calibrated_80_10_10", manifest_digest="a" * 64
        ))
        experiment_id = get_experiment_id(config)
        with self.assertRaisesRegex(ValueError, "only accepts legacy"):
            _verify_gnn_config(config, "G7-A", experiment_id)

    def test_global_comparison_rejects_calibrated_metric_rows(self):
        config = GNNConfig()
        experiment_id = get_experiment_id(config)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics_dir = root / "data/results/gnn" / experiment_id
            metrics_dir.mkdir(parents=True)
            model_seed = root / "data/models/gnn" / experiment_id / "1"
            model_seed.mkdir(parents=True)
            (model_seed / "config.json").write_text(config.to_json())
            pd.DataFrame([{
                "variant": experiment_id, "seed": 1, "split": "validation",
                "MAE": 1.0, "RMSE": 1.2, "R2": 0.5,
                "coverage": 0.9, "n_samples": 10,
                "split_protocol": "calibrated_80_10_10",
                "external_manifest_digest_sha256": "a" * 64,
            }]).to_csv(metrics_dir / "metrics.csv", index=False)
            with self.assertRaisesRegex(ValueError, "only accepts legacy results"):
                _gnn(root, "G7-A", {"experiment_id": experiment_id})

    def test_reject_duplicate_and_unapproved_g7c(self):
        selection = default_selection()
        selection['G7-C']['experiment_id'] = 'another-experiment'
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                load_results(directory, selection)
        config = GNNConfig(atomic_features=AtomicFeaturesConfig(density_enabled=True, curvature_enabled=True),
                           normalization=NormalizationConfig(dg_features=('rho', 'K')))
        with self.assertRaises(ValueError):
            _verify_gnn_config(config, 'G7-C', G7C_ID)


if __name__ == '__main__':
    unittest.main()
