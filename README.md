# admet-ml

Machine-learning and cheminformatics project for predicting ADMET properties from molecular structure.

The current benchmark is aqueous solubility (`logS`) on the Therapeutics Data Commons (TDC) `Solubility_AqSolDB` dataset. The repository contains both classical molecular-representation experiments and an experimental 3D geometric graph-neural-network pipeline.

## Current status

The project currently includes:

- conventional descriptors and molecular fingerprints;
- 3D conformer-derived and geometric representations (G0–G6);
- reusable atom, edge, density, curvature, graph, dataset, and normalization components for G7;
- a PyTorch Geometric molecular GNN baseline using GINE message passing;
- raw graph generation and training with smoke and full-run modes;
- scaffold-aware validation and comparison utilities.

Phase 11 is complete and validated: notebook 09 runs end to end, saves evaluation and comparison results, and presents the performance, coverage, paired differences, generalization gaps, and residual analyses. The remaining work focuses on geometric invariance verification and the inference layer for new molecules, including applicability-domain assessment and predictive uncertainty. The repository remains a research project rather than a production-ready ADMET prediction system.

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

The classical baseline includes Lipinski/ESOL-inspired descriptors, extended descriptors, MACCS keys, Morgan fingerprints, and combinations of these representations. The experiments investigate generalization to unseen scaffolds.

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
- `x` concatenates the node features consumed by the model;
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
2. `07_gnn_graph_generation.ipynb` — build, validate, and cache raw graphs for all loaded conformers. This notebook has no `SMOKE_MODE` switch.
3. `08_gnn_training.ipynb` — train G7 models. `SMOKE_MODE=True` runs a small reproducible check; `False` enables the full experimental configuration.
4. `09_gnn_evaluation.ipynb` — generate metrics, predictions, coverage summaries, residual analyses, and model comparisons.

Notebook 08 defaults to `SMOKE_MODE = True`: seed 0, at most two graphs per train/validation subset, and one epoch. It requires the raw graph cache and TDC split data. Checkpoints are written to a temporary directory and removed at the end; this mode does not produce the persistent artifacts needed by notebook 09.

For full training, set `SMOKE_MODE = False` and use **Restart & Run All**. It runs seeds 0–4 and saves artifacts under the configuration-derived `experiment_id`. Notebook 09 expects matching configuration, graph cache, and persistent checkpoints for those seeds.

For the classical comparison, run notebooks 01–04 to prepare the benchmark, processed features, and XGBoost results. In particular, 09 requires these outputs from 03 and 04:

- `data/processed/aqsoldb/train_val_metadata.csv`
- `data/processed/aqsoldb/train_val_target.parquet`
- `data/results/aqsoldb/validation_metrics.csv`
- `data/results/aqsoldb/validation_predictions.csv`

Missing or incompatible inputs cause evaluation to stop explicitly. TDC may download benchmark data on the first run. Existing compatible conformer artifacts can be reused instead of regenerating them.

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

These instructions describe `gnn-agentic`. Clone the branch explicitly:

```bash
git clone --branch gnn-agentic https://github.com/alexcorbero/admet-ml.git
cd admet-ml
python -m venv .venv
```

Activate the environment:

**Linux/macOS**

```bash
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Experimental CUDA environment

`requirements.txt` pins a CUDA 12.6 PyTorch build. GPU execution requires a compatible NVIDIA driver. These pins differ from the lightweight CPU environment used by CI; the CI workflow does not validate installation of the complete experimental environment.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install PyTDC --no-deps
python -m pip install xgboost pyarrow jupyterlab
python -m pip check
```

The additional packages cover imports absent from requirements: XGBoost for classical training, PyArrow for Parquet inputs/outputs, and JupyterLab for the notebook interface. TDC is installed separately with `--no-deps` to avoid replacing the pinned stack. That flag does not install TDC's declared dependencies: resolve any issues reported by `pip check` and verify imports before running experiments.

PyTDC, XGBoost, PyArrow, JupyterLab, and the existing `ipykernel` requirement are not version-pinned. This is not yet a complete environment lock; record the resolved versions alongside experiment results.

```bash
python -c "import torch, torch_geometric, rdkit, xgboost, pyarrow; from tdc.benchmark_group import admet_group; print('CUDA available:', torch.cuda.is_available())"
```

### CPU model-test environment

For a separate, minimal environment matching the model-test dependency recipe in [CI](.github/workflows/gnn-config-tests.yml), use Python 3.11 and create/activate a fresh virtual environment, then run:

```bash
python -m pip install numpy==1.26.4 rdkit==2023.9.6
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-geometric==2.6.1
python -m unittest discover -s tests/models -p "test_*.py" -v
```

This recipe is for model tests, not the full AqSolDB notebook workflow. Do not subsequently install the CUDA requirements into that environment. A full CPU notebook environment still needs a separately resolved scientific/TDC stack; the repository does not provide a CPU lockfile.

### Launching notebooks

Use the experimental environment, register its kernel, and launch JupyterLab with the repository root on the Python import path. Run the following from the repository root.

```bash
python -m ipykernel install --user --name admet-ml --display-name "Python (admet-ml)"
```

**Linux/macOS**

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
cd notebooks
python -m jupyterlab
```

**Windows PowerShell**

```powershell
$repoRoot = (Get-Location).Path
$env:PYTHONPATH = "$repoRoot;$env:PYTHONPATH"
Set-Location notebooks
python -m jupyterlab
```

Select **Python (admet-ml)** in JupyterLab. Notebooks 07–09 expect the kernel working directory to be `notebooks/` because they derive the repository root from its parent; the import path above makes `src` available before the first cell. In another frontend, configure the same kernel, working directory, and import path.

The legacy feature-engineering notebook 03 still imports `imp`; that import is incompatible with Python 3.12+. Python 3.11 is used by CI, but compatibility of the complete pinned experimental environment must be checked separately.

## Running tests

From the repository root:

```bash
python -m unittest discover -s tests/features -p "test_*.py" -v
python -m unittest discover -s tests/gnn -p "test_*.py" -v
python -m unittest discover -s tests/models -p "test_*.py" -v
```

Use explicit directories: discovery from `tests/` alone can omit `features/` and `gnn/`, which lack `__init__.py`. Inspect skipped tests as well as failures; missing optional dependencies can prevent parts of the suite from running. CI uses separate dependency sets and is not evidence of a full experimental run.

The test suite covers configuration, atom and edge features, density/DG features, graph construction, batching, normalization, cache compatibility, model forward/backward behavior, and edge cases.

## Data, caches, and results

The current Git tree includes the conformer artifacts; other generated data paths are ignored. The implemented pipeline writes the following artifacts when the corresponding stage succeeds. Notebook 08 smoke mode only writes temporary artifacts; full training is required for persistent checkpoints.

```text
data/conformers/aqsoldb/
├── conformers.pkl
├── manifest.json
└── excluded.csv

data/graphs/aqsoldb/<graph_config_id>/
├── graphs.pt
├── manifest.json
└── excluded.csv

data/models/gnn/<experiment_id>/<seed>/
├── config.json
├── model.pt
├── normalizer.json
└── split_metadata.json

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

Phase 11 includes validated persistence of the comparison CSV files, end-to-end execution of notebook 09, and the evaluation tables and figures. These outputs support comparison of GNN and classical models on compatible seeds and splits, including native coverage and common-row comparisons.

Normalizers are fitted on training graphs only. Cache and experiment identifiers must encode the relevant graph or training configuration so incompatible artifacts are rejected rather than silently reused.

## Validation strategy

The project uses scaffold-aware train/validation partitions and multiple seeds where available. The main regression metrics are:

- MAE — primary metric;
- RMSE — emphasizes large errors;
- R² — explained target variance.

The evaluation also tracks sample count, coverage, residuals, train-validation gaps, solubility-range errors, and molecule-level failures. Comparisons between models require compatible target, seed, scaffold split, metric definitions, and coverage. When coverage differs, native metrics and metrics on the common `row_id` intersection should be reported separately.

## Scientific questions and interpretation

The scientific goal retained from the classical workflow is to understand which representations generalize to unseen scaffolds. Key questions are whether geometry adds complementary signal beyond descriptors/fingerprints, whether local density and curvature improve G7, and how errors vary across poorly represented solubility ranges.

Keeping XGBoost fixed across engineered representations helps isolate the effect of the features. G7 supports the planned ablations G7-A (chemistry and 3D), G7-B (plus density), and G7-C (plus curvature). Supporting these configurations does not establish their comparative performance.

Permutation importance, SHAP, global feature importance, and local explanations remain planned. Applicability-domain and uncertainty estimates are also future work; the illustrative ADMET profile above is not a calibrated prediction interface.

## Roadmap

### Completed

- AqSolDB acquisition and exploration;
- scaffold-aware classical baselines;
- G0–G6 molecular and geometric representations;
- G7 configuration, atom/edge features, density/curvature features, graph construction, cache, normalization, and GINE model;
- raw graph generation and smoke/full training orchestration;
- phase 11 evaluation: checkpoint loading, train/validation predictions, metrics, coverage, comparison with classical models, paired seed differences, generalization gaps, and residual analysis;
- comparison-result persistence and end-to-end execution of notebook 09, including validated tables and figures.

### Remaining work: invariance and inference

- verify invariance to translation, rotation, and coherent graph permutation;
- provide a reusable inference workflow for new SMILES, from input validation and conformer/graph generation to predictions using saved checkpoints and train-fitted normalizers;
- assess the applicability domain of new molecules relative to the training chemical space;
- estimate and report predictive uncertainty and confidence;
- expose predictions, applicability-domain information, and uncertainty through a consistent molecule-level interface.

The existing model `forward()` and evaluation code provide prediction components. The reusable new-molecule inference workflow and applicability-domain/uncertainty reporting remain to be developed.

### Longer-term research directions

- combinations of conventional 2D and geometric representations, and analysis of their complementary signal;
- permutation importance, SHAP, and molecule-level interpretation;
- multiple-conformer representations;
- equivariant E(3)/SE(3) models;
- additional ADMET regression and classification endpoints;
- extension of the inference interface to a broader multi-endpoint ADMET profile.

## Documentation

The G7 contract and implementation decisions are documented in:

- [Specification](docs/gnn/spec.md)
- [Architecture](docs/gnn/architecture.md)
- [Tasks](docs/gnn/tasks.md)
- [AI collaboration rules](docs/gnn/reglesIA.md)

The repository is an evolving research and learning project. Results should not be interpreted as validated clinical or production ADMET predictions.
