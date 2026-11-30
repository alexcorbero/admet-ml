# admet-ml

Machine-learning and cheminformatics project for predicting ADMET properties from molecular structure.

The current benchmark is aqueous solubility (`logS`) on the Therapeutics Data Commons (TDC) `Solubility_AqSolDB` dataset. The repository contains both classical molecular-representation experiments and an experimental 3D geometric graph-neural-network pipeline.

## Current status

The project currently includes:

- conventional descriptors and molecular fingerprints;
- 3D conformer-derived and geometric representations (G0–G6);
- reusable atom, edge, density, curvature, graph, dataset, and normalization components for G7;
- a PyTorch Geometric molecular GNN baseline using GINE message passing;
- smoke-mode graph generation and training notebooks;
- scaffold-aware validation and comparison utilities.

The G7 implementation is still experimental. Final comparison persistence, full evaluation verification, geometric invariance checks, and the complete integration suite remain in progress. The repository is not a production-ready ADMET prediction system.

## Project vision

The long-term goal is a modular pipeline that takes a molecular SMILES string and produces predictions for multiple ADMET endpoints, together with applicability-domain and uncertainty estimates.

The values below are illustrative only and are not current model outputs:

```text
SMILES
 │
 ├─ Physicochemical
 │    logS             -2.7 ± 0.5
 │    logP              2.9
 │    MW              341
 │
 ├─ Absorption
 │    Caco-2           moderate
 │    HIA              82 %
 │    P-gp substrate    31 %
 │
 ├─ Distribution
 │    BBB               18 %
 │    PPB               91 %
 │
 ├─ Metabolism
 │    CYP3A4 inhibitor  high risk
 │    CYP2D6 inhibitor  low risk
 │
 ├─ Excretion
 │    clearance         ...
 │    half-life         ...
 │
 └─ Toxicity
      hERG              medium risk
      AMES              low risk
      DILI              medium risk

Applicability domain: HIGH
Overall confidence: MEDIUM
```

## Molecular representations

The representation pipeline progresses from fixed-length engineered features to learned geometric representations:

| Stage | Representation | Purpose |
|---|---|---|
| G0 | Descriptors and molecular fingerprints | Non-geometric baseline |
| G1 | RDKit 3D shape descriptors | Lightweight 3D baseline |
| G2 | Pairwise atomic-distance statistics | Rotation- and translation-invariant baseline |
| G3 | Element-pair radial features | Local distance representation |
| G4 | Element-resolved density fields | Continuous local molecular environment |
| G5 | Mean and Gaussian curvature summaries | Differential-geometric representation |
| G6 | Element-resolved multiscale curvature | DG-GL-inspired engineered representation |
| G7 | 3D molecular graph neural network | Learned geometric representation |

G0–G6 use a common XGBoost evaluation framework. G7 operates directly on molecular conformer graphs and uses chemical and geometric information at atom and edge level.

## G7 molecular graph pipeline

Each molecule is represented by a PyTorch Geometric `Data` object:

- nodes correspond to atoms;
- `z` stores atomic numbers;
- `x_chem` stores local chemical features;
- `x_dg` stores optional density and curvature features;
- `pos` stores the validated 3D coordinates;
- `edge_index` stores covalent, radius, or hybrid connectivity;
- `edge_attr` stores bond features, distances, and Gaussian RBF features;
- `y` stores the target value.

The GNN uses an atomic-number embedding, node encoding, GINE message passing, configurable normalization/activation/dropout/residuals, global pooling, and a scalar readout. The model exposes:

```python
embedding = model.encode(data)
prediction = model(data)
```

Cartesian coordinates are retained for graph construction and validation. They are not concatenated directly into the GINE node input; 3D information enters through invariant distance, density, and curvature features.

## Experimental workflow

```text
AqSolDB
  │
  ▼
Prepare validated 3D conformers
  │
  ▼
Generate raw molecular graphs
  │
  ▼
Fit normalization on train only
  │
  ▼
Train GNN with validation-based early stopping
  │
  ▼
Evaluate train/validation predictions
  │
  ▼
Compare GNN and classical models
```

The current notebook workflow is:

1. `prepare_conformers.ipynb` — generate and persist one selected conformer per molecule.
2. `07_gnn_graph_generation.ipynb` — build, validate, and cache raw graphs.
3. `08_gnn_training.ipynb` — train G7 models. `SMOKE_MODE=True` runs a small reproducible check; `False` enables the full experimental configuration.
4. `09_gnn_evaluation.ipynb` — generate metrics, predictions, coverage summaries, residual analyses, and model comparisons.

The earlier notebooks contain the data-acquisition, exploration, feature-engineering, classical modelling, and G0–G6 geometry workflows.

## Repository structure

```text
admet-ml/
├── data/
│   └── conformers/
│
├── docs/
│   └── gnn/
│       ├── spec.md
│       ├── architecture.md
│       ├── tasks.md
│       └── reglesIA.md
│
├── notebooks/
│   ├── 01_data_acquisition.ipynb
│   ├── 02_data_exploration.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   ├── 06_geometry_representation.ipynb
│   ├── 07_gnn_graph_generation.ipynb
│   ├── 08_gnn_training.ipynb
│   ├── 09_gnn_evaluation.ipynb
│   └── prepare_conformers.ipynb
│
├── src/
│   ├── features/
│   ├── gnn/
│   │   ├── config.py
│   │   ├── atom_features.py
│   │   ├── edge_features.py
│   │   ├── density_features.py
│   │   ├── edge_features.py
│   │   ├── graph_builder.py
│   │   ├── normalizer.py
│   │   └── dataset.py
│   └── models/
│       └── gnn.py
│
├── tests/
│   ├── features/
│   ├── gnn/
│   └── models/
│
├── requirements.txt
└── README.md
```

The `src/features/` package contains reusable G0–G6 feature engineering. The `src/gnn/` package builds and validates G7 graphs and handles configuration, datasets, caching, and normalization. The `src/models/` package contains the learned model.

## Installation

The checked-in requirements currently target PyTorch CUDA 12.6 and require a compatible NVIDIA driver for GPU execution.

```bash
git clone https://github.com/alexcorbero/admet-ml.git
cd admet-ml

python -m venv .venv
```

Activate the environment:

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows**

```powershell
.venv\\Scripts\\Activate.ps1
```

Install the pinned dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

TDC is installed separately because the project pins its scientific and PyTorch dependencies independently:

```bash
python -m pip install PyTDC --no-deps
```

For CPU-only execution, use a PyTorch and PyTorch Geometric installation compatible with the target machine instead of assuming the CUDA wheels in `requirements.txt`.

## Running tests

From the repository root:

```bash
python -m unittest discover -s tests -p 'test_*.py' -v
```

The test suite covers configuration, atom and edge features, density/DG features, graph construction, batching, normalization, cache compatibility, model forward/backward behavior, and edge cases.

## Data, caches, and results

Generated data is intentionally ignored by Git except for the conformer cache path. A typical run produces:

```text
data/conformers/aqsoldb/
├── conformers.pkl
├── manifest.json
└── excluded.csv

data/graphs/aqsoldb/<graph_config_id>/
├── graphs.pt
└── manifest.*

data/models/gnn/<experiment_id>/<seed>/
├── config.json
├── model.pt
└── normalizer.*

data/results/gnn/<experiment_id>/
├── history_seed_<seed>.csv
├── metrics.csv
├── train_predictions.csv
└── validation_predictions.csv

data/results/comparison/
├── model_metrics.csv
├── model_predictions.csv
└── paired_seed_differences.csv
```

Normalizers are fitted on training graphs only. Cache and experiment identifiers must encode the relevant graph or training configuration so incompatible artifacts are rejected rather than silently reused.

## Validation strategy

The project uses scaffold-aware train/validation partitions and multiple seeds where available. The main regression metrics are:

- MAE — primary metric;
- RMSE — emphasizes large errors;
- R² — explained target variance.

The evaluation also tracks sample count, coverage, residuals, train-validation gaps, solubility-range errors, and molecule-level failures. Comparisons between models require compatible target, seed, scaffold split, metric definitions, and coverage. When coverage differs, native metrics and metrics on the common `row_id` intersection should be reported separately.

## Roadmap

### Completed or implemented

- AqSolDB acquisition and exploration;
- scaffold-aware classical baselines;
- G0–G6 molecular and geometric representations;
- G7 configuration, atom/edge features, density/curvature features, graph construction, cache, normalization, and GINE model;
- smoke-mode graph generation and training workflow.

### Remaining G7 work

- persist final comparison results under `data/results/comparison/`;
- execute and verify `09_gnn_evaluation.ipynb` end to end;
- finalize evaluation tables and figures;
- verify translation, rotation, and coherent graph-permutation invariances;
- complete checkpoint/normalizer roundtrip and full GNN integration checks;
- compare engineered G0–G6 representations with learned G7 representations on compatible splits.

### Longer-term work

- multiple-conformer representations;
- equivariant E(3)/SE(3) models;
- uncertainty and applicability-domain estimation;
- additional ADMET regression and classification endpoints;
- unified molecule-level ADMET prediction interface.

## Documentation

The G7 contract and implementation decisions are documented in:

- [Specification](docs/gnn/spec.md)
- [Architecture](docs/gnn/architecture.md)
- [Tasks](docs/gnn/tasks.md)
- [AI collaboration rules](docs/gnn/reglesIA.md)

The repository is an evolving research and learning project. Results should not be interpreted as validated clinical or production ADMET predictions.
