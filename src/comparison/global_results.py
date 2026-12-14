"""Explicit, read-only adapters for persisted AqSolDB experiment results."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.gnn.config import GNNConfig, get_experiment_id

SEEDS = (1, 2, 3, 4)
CLASSICAL_REPRESENTATIONS = ('G0', 'G1', 'G3', 'G4', 'G5', 'G6')
REPRESENTATIONS = (*CLASSICAL_REPRESENTATIONS, 'G7-A', 'G7-B', 'G7-C')
G7C_ID = 'gnn-g7-c-72fce21adb94ba83555508becff3995c59019d77b15131d4524f9ca30440328b'
METRICS = ('MAE', 'RMSE', 'R2', 'coverage', 'n_samples')
COLUMNS = ['representation', 'experiment_id', 'seed', 'split', *METRICS]


def default_selection():
    """The legacy CSV is explicitly selected by model and feature-set name."""
    result = {rep: {'kind': 'xgboost', 'metrics': 'data/results/aqsoldb/validation_metrics.csv',
                    'predictions': 'data/results/aqsoldb/validation_predictions.csv',
                    'features': rep, 'model': 'xgb_model'} for rep in CLASSICAL_REPRESENTATIONS}
    result.update({'G7-A': {'kind': 'gnn', 'experiment_id': None},
                   'G7-B': {'kind': 'gnn', 'experiment_id': None},
                   'G7-C': {'kind': 'gnn', 'experiment_id': G7C_ID}})
    return result


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_gnn_config(config, rep, experiment_id):
    if config.split_protocol.protocol != 'legacy':
        raise ValueError(
            f'{experiment_id}: global representation comparison only accepts legacy GNN experiments'
        )
    if config.g7_variant != rep:
        raise ValueError(f'{experiment_id}: config does not match {rep}')
    if get_experiment_id(config) != experiment_id and get_experiment_id(config, legacy=True) != experiment_id:
        raise ValueError(f'{experiment_id}: config hash mismatch')
    if rep == 'G7-C':
        a, n = config.atomic_features, config.normalization
        if (experiment_id != G7C_ID or a.dg_kernel != 'lorentz'
                or a.dg_kernel_configs != ((2.0, 1.3),)
                or a.density_transform != 'identity'
                or n.dg_features != ('rho', 'K')
                or set(n.curvature_source_elements or ()) != {'C', 'H', 'N', 'O'}
                or n.curvature_outlier_policy != 'none'):
            raise ValueError('G7-C must be the specified Lorentz rho/K CHNO experiment')


def _valid_metric_rows(frame, rep):
    missing = set(COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f'{rep}: missing columns {sorted(missing)}')
    frame = frame[COLUMNS].copy()
    frame['seed'] = pd.to_numeric(frame['seed'], errors='raise')
    if frame['seed'].isna().any() or (frame['seed'] % 1 != 0).any():
        raise ValueError(f'{rep}: invalid seed')
    frame['seed'] = frame['seed'].astype(int)
    frame = frame[frame['seed'].isin(SEEDS) & frame['split'].isin(('train', 'validation'))].copy()
    if frame.duplicated(['seed', 'split']).any():
        raise ValueError(f'{rep}: duplicate seed/split rows')
    for metric in METRICS:
        frame[metric] = pd.to_numeric(frame[metric], errors='raise')
        if np.isinf(frame[metric].dropna()).any():
            raise ValueError(f'{rep}: infinite {metric}')
    if ((frame['coverage'].dropna() < 0) | (frame['coverage'].dropna() > 1)).any():
        raise ValueError(f'{rep}: coverage must be a fraction')
    n = frame['n_samples'].dropna()
    if ((n <= 0) | (n % 1 != 0)).any():
        raise ValueError(f'{rep}: invalid sample count')
    return frame


def _classic(root, rep, spec):
    path = root / spec['metrics']
    predictions = root / spec['predictions']
    if not path.is_file():
        return [], {'status': 'missing_metrics', 'metrics_path': str(path)}
    frame = pd.read_csv(path)
    required = {'features', 'model', 'seed', *(f'{p}_{m}' for p in ('train', 'valid') for m in ('MAE', 'RMSE', 'R2'))}
    if not required <= set(frame):
        raise ValueError(f'{path}: missing columns {sorted(required - set(frame))}')
    frame = frame[(frame['features'] == spec['features']) & (frame['model'] == spec['model'])]
    counts = {}
    if predictions.is_file():
        pred = pd.read_csv(predictions)
        if not {'seed', 'features', 'model'} <= set(pred):
            raise ValueError(f'{predictions}: missing prediction identity columns')
        pred = pred[(pred['features'] == spec['features']) & (pred['model'] == spec['model'])]
        counts = pred.groupby('seed').size().to_dict()
    rows = []
    for _, row in frame.iterrows():
        for split, prefix in (('train', 'train'), ('validation', 'valid')):
            rows.append({'representation': rep, 'experiment_id': None, 'seed': row['seed'], 'split': split,
                         'MAE': row[f'{prefix}_MAE'], 'RMSE': row[f'{prefix}_RMSE'], 'R2': row[f'{prefix}_R2'],
                         # Legacy 04 records no split denominator or train count.
                         'n_samples': counts.get(row['seed'], np.nan) if split == 'validation' else np.nan,
                         'coverage': np.nan})
    meta = {'status': 'loaded' if rows else 'missing_representation', 'model': spec['model'],
            'features': spec['features'], 'metrics_path': str(path), 'metrics_sha256': _digest(path),
            'coverage_note': 'Legacy 04 metrics have no original split denominator; coverage unknown.'}
    if predictions.is_file():
        meta.update(predictions_path=str(predictions), predictions_sha256=_digest(predictions))
    return rows, meta


def _gnn(root, rep, spec):
    experiment_id = spec.get('experiment_id')
    if not experiment_id:
        return [], {'status': 'experiment_not_selected'}
    if Path(experiment_id).name != experiment_id:
        raise ValueError('experiment_id must be a directory name')
    if rep == 'G7-C' and experiment_id != G7C_ID:
        raise ValueError('G7-C experiment_id is not the specified reference')
    path = root / 'data/results/gnn' / experiment_id / 'metrics.csv'
    model_dir = root / 'data/models/gnn' / experiment_id
    configs = sorted(model_dir.glob('*/config.json')) if model_dir.is_dir() else []
    if not path.is_file():
        return [], {'status': 'missing_metrics', 'experiment_id': experiment_id, 'metrics_path': str(path)}
    if not configs:
        return [], {'status': 'missing_config', 'experiment_id': experiment_id, 'metrics_path': str(path)}
    verified = {}
    for config_path in configs:
        try:
            seed = int(config_path.parent.name)
        except ValueError:
            continue
        if seed not in SEEDS:
            continue
        payload = json.loads(config_path.read_text())
        config = GNNConfig.from_dict(payload)
        _verify_gnn_config(config, rep, experiment_id)
        verified[seed] = {'config_path': str(config_path), 'sha256': _digest(config_path),
                          'graph_config_id': config.graph_config_id, 'configuration': payload}
    frame = pd.read_csv(path)
    if 'variant' not in frame or not (frame['variant'] == experiment_id).all():
        raise ValueError(f'{path}: missing or mismatched experiment identity')
    if 'split_protocol' in frame:
        protocols = frame['split_protocol']
        if protocols.isna().any() or not protocols.eq('legacy').all():
            raise ValueError(
                f'{path}: notebook 10 only accepts legacy results; calibrated protocols are separate'
            )
    if any(column in frame and frame[column].notna().any() for column in (
        'external_manifest_digest_sha256', 'internal_manifest_digest_sha256'
    )):
        raise ValueError(f'{path}: calibrated split metadata cannot enter the legacy comparison')
    frame = frame.assign(representation=rep, experiment_id=experiment_id)
    validated = _valid_metric_rows(frame, rep)
    missing_configs = sorted(set(validated['seed']) - set(verified))
    if missing_configs:
        raise ValueError(f'{experiment_id}: missing seed config(s) {missing_configs}')
    meta = {'status': 'loaded', 'experiment_id': experiment_id, 'metrics_path': str(path),
            'metrics_sha256': _digest(path), 'seed_configs': verified}
    return validated.to_dict('records'), meta


def load_results(root, selection):
    root = Path(root)
    if set(selection) != set(REPRESENTATIONS):
        raise ValueError('selection must specify G0, G1, G3–G6 and G7-A/B/C')
    rows, manifest = [], {}
    for rep in REPRESENTATIONS:
        spec = selection[rep]
        if rep.startswith('G7-') and spec.get('kind') == 'gnn':
            values, metadata = _gnn(root, rep, spec)
        elif rep in CLASSICAL_REPRESENTATIONS and spec.get('kind') == 'xgboost':
            if spec.get('features') != rep:
                raise ValueError(f'{rep}: feature selection mismatch')
            values, metadata = _classic(root, rep, spec)
        else:
            raise ValueError(f'{rep}: incompatible source type')
        frame = _valid_metric_rows(pd.DataFrame(values, columns=COLUMNS), rep)
        metadata['available_validation_seeds'] = sorted(frame.loc[frame['split'].eq('validation'), 'seed'].tolist())
        metadata['missing_validation_seeds'] = sorted(set(SEEDS) - set(metadata['available_validation_seeds']))
        manifest[rep] = metadata
        rows.extend(frame.to_dict('records'))
    return pd.DataFrame(rows, columns=COLUMNS), manifest


def aggregate_validation(rows):
    """Only a complete set of four seed values yields a primary statistic."""
    validation = rows[(rows['split'] == 'validation') & rows['seed'].isin(SEEDS)]
    result = []
    for rep in REPRESENTATIONS:
        group = validation[validation['representation'] == rep]
        entry = {'representation': rep, 'seeds_available': ','.join(map(str, sorted(group['seed'].tolist()))),
                 'n_seeds': len(group)}
        for metric in METRICS:
            values = group[metric].dropna().astype(float)
            complete = len(group) == len(SEEDS) and len(values) == len(SEEDS)
            entry.update({f'{metric}_mean': values.mean() if complete else np.nan,
                          f'{metric}_std': values.std(ddof=1) if complete else np.nan,
                          f'{metric}_min': values.min() if complete else np.nan,
                          f'{metric}_max': values.max() if complete else np.nan,
                          f'{metric}_n_seeds': len(values)})
        result.append(entry)
    return pd.DataFrame(result)


def generalization_gap(rows):
    selected = rows[rows['seed'].isin(SEEDS)]
    train = selected[selected['split'] == 'train'][['representation', 'seed', 'MAE']]
    valid = selected[selected['split'] == 'validation'][['representation', 'seed', 'MAE']]
    joined = train.merge(valid, on=['representation', 'seed'], suffixes=('_train', '_validation'), validate='one_to_one')
    joined['gap_MAE'] = joined['MAE_validation'] - joined['MAE_train']
    return joined
