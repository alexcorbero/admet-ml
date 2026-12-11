# Arquitectura G7 — GNN molecular 3D

## 1. Estructura

```text
admet-ml/
├── data/
│   ├── conformers/
│   ├── graphs/
│   └── results/
│       ├── aqsoldb/
│       ├── gnn/
│       └── comparison/
│
├── src/
│   ├── features/                  # G0–G6
│   ├── gnn/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── atom_features.py
│   │   ├── edge_features.py
│   │   ├── density_features.py
│   │   ├── graph_builder.py
│   │   ├── normalizer.py
│   │   └── dataset.py
│   │
│   └── models/
│       └── gnn.py
│
├── notebooks/
│   ├── prepare_aqsoldb_conformers.ipynb
│   ├── 07_gnn_graph_generation.ipynb
│   ├── 08_gnn_training.ipynb
│   └── 09_gnn_evaluation.ipynb
│
├── tests/
│   └── gnn/
│
└── docs/
    └── gnn/
        ├── spec.md
        ├── architecture.md
        ├── tasks.md
        └── reglesIA.md
```

## 2. Flujo

```text
                  AqSolDB
                     │
                     ▼
        prepare_aqsoldb_conformers
                     │
                     ▼
             RDKit MolFromSmiles
                     │
                     ▼
             Chem.AddHs()
                     │
                     ▼
             Generate conformers
                     │
                     ▼
             Optimize conformers
                     │
                     ▼
          Select lowest valid energy
                     │
                     ▼
            Validate 3D geometry
                     │
              ┌──────┴──────┐
              ▼             ▼
         Valid mols      Excluded mols
              │             │
              ▼             ▼
       conformers.pkl   excluded.csv
              │
              ▼
       07_gnn_graph_generation
              │
              ├─ atom_features.py ─────► z, x_chem
              ├─ density_features.py ──► x_dg
              ├─ edge_features.py ─────► edge_index, edge_attr
              └─ conformer ────────────► pos
                           │
                           ▼
                     graph_builder.py
                           │
                           ▼
                        PyG Data
                           │
                           ▼
                    raw graph cache
                           │
                           ▼
                    08_gnn_training
                           │
                           ▼
                  checkpoint + history
                           │
                           ▼
                   09_gnn_evaluation
                           │
                           ▼
                   common comparison
                   ```

## 3. Dependencias

```text
src/features ───────────────► gnn/density_features

config ─────────────────────► atom_features
                           ├► edge_features
                           ├► density_features
                           ├► graph_builder
                           ├► normalizer
                           └► model

atom_features ──┐
edge_features ──┼───────────► graph_builder ─► dataset
density_features┘

graph_builder ─► Data
normalizer ───► Data normalizado
                    │
                    ▼
               DataLoader
                    │
                    ▼
               models/gnn.py
```

Reglas:

- `src/features/` no depende de `src/gnn/`;
- los módulos de features no dependen del modelo;
- `graph_builder.py` no entrena ni normaliza;
- `models/gnn.py` no usa RDKit;
- `models/gnn.py` no importa `graph_builder.py` ni `normalizer.py`; recibe objetos Data/Batch ya construidos y, cuando corresponda, normalizados.
- 07 no entrena;
- 08 no realiza la comparación final;
- 09 no modifica pesos ni normalizers.

## 4. Contratos de módulos

### `config.py`

Define:

```python
GraphConfig
AtomicFeaturesConfig
ModelConfig
TrainingConfig
NormalizationConfig
GNNConfig
```

Debe ser serializable y no depender de RDKit/PyTorch.

`AtomicFeaturesConfig.density_transform` controla la transformación numérica
de las features DG continuas (`identity` o `signed_log1p`). Las máscaras de
validez no se transforman.

### `atom_features.py`

API:

```python
get_atom_feature_names()
build_atom_features(mol)
```

Salida:

```text
z       [N]
x_chem  [N, F_chem]
```

Responsabilidad: química local por átomo.

### `edge_features.py`

API:

```python
get_edge_feature_names(config)
build_edge_features(mol, conf_id, config)
```

Salida:

```text
edge_index  [2, E]
edge_attr   [E, F_edge]
```

Responsabilidad: conectividad covalente/radius/hybrid y atributos
químicos/geométricos de arista.

La geometría de arista base utiliza distancia 3D y Gaussian RBF.
Los kernels exponential/Lorentz pertenecen a las features DG de nodos y no
forman parte de `edge_attr` en la representación base.

### `density_features.py`

API:

```python
get_density_feature_names(config)
build_density_features(mol, conf_id, config)
```

Salida:

```text
x_dg  [N, F_dg]
```

Responsabilidad: densidad y curvatura local por átomo, sin agregación molecular.

### `graph_builder.py`

API:

```python
get_node_feature_names(config)
get_graph_feature_names(config)
build_graph(...)
```

Responsabilidad: componer un `torch_geometric.data.Data`.

No ajusta scalers.

### `normalizer.py`

API esperada:

```python
GraphFeatureNormalizer.from_config(config)
fit(train_graphs)
transform_graph(graph)
transform_graphs(graphs)
```

Responsabilidad: normalización ajustada exclusivamente con train.

T14.1: el normalizador admite `none` y `train_quantile_mask`.
La configuración de normalización pertenece al experimento (no a la caché).
En modo filtrado, `fit` aprende umbrales por canal sobre `abs(H)` y
`abs(K)` en train (mínimo 100 observaciones válidas) y excluye conjuntamente
las cuatro curvaturas de un canal cuando alguno excede su umbral.
`transform_graph` conserva los tensores de entrada, actualiza la máscara
`curvature_valid` efectiva y deja ceros neutros en los valores descartados.
`normalizer.json` v2 persiste los umbrales; v1 sigue siendo legible para
la política histórica `none`.


T15.1: el normalizador puede proyectar las características DG crudas (6
columnas por canal) a la vista de entrada `hk` (4 columnas: densidad,
H, K, máscara), eliminando ambas curvaturas principales **después** de
normalizar. `fit` no ajusta estadísticas de columnas descartadas.
La proyección reconstruye `x = concat(x_chem, x_dg)` y deja el grafo crudo
sin modificar. La configuración seleccionada se verifica al cargar
`normalizer.json`: `all` conserva formatos v1/v2, mientras `hk` usa v3
para identificar explícitamente la selección. Los modelos GINE consumen
las dimensiones resultantes mediante el encoder dinámico.

T16.1 generaliza la proyección a subconjuntos DG arbitrarios. Los nombres se
resuelven sobre el esquema crudo y en su orden original; las máscaras se
retienen solo si hay curvaturas seleccionadas. La selección vacía también
reconstruye `x` y `x_dg`. El normalizador v4 persiste y valida las selecciones
nuevas; las opciones históricas `all` y `hk` mantienen sus formatos e IDs.
El filtrado opcional de outliers conserva sus umbrales y criterios originales.

T16.2 restringe en la misma proyección las curvaturas y máscaras por canal
fuente, conservando todas las densidades seleccionadas. La selección se valida
contra el esquema de canales y se persiste en normalizer v5; las versiones
anteriores siguen vigentes para selecciones históricas. Si se emplea filtrado
de outliers, los umbrales de la nueva selección cubren solo canales retenidos.

### `dataset.py`

Responsabilidad:

- construir datasets de grafos;
- cachear/cargar grafos crudos;
- mantener metadata;
- seleccionar subsets por IDs de split (`row_id` para AqSolDB; `mol_id` original puede repetirse);
- validar compatibilidad del cache.

No decide los scaffold splits.

### `src/models/gnn.py`

API:

```python
class MolecularGNN(nn.Module):
    def encode(self, data):
        ...

    def forward(self, data):
        ...
```

Arquitectura inicial:

```text
z ─► embedding ─┐
                ├► node encoder
x ──────────────┘
       │
       ▼
message passing × L
       │
       ▼
global pooling
       │
       ├► encode() = molecular embedding
       │
       ▼
readout
       │
       ▼
prediction
```

GINE será el operador inicial de message passing.

El modelo consume:
- z
- x
- edge_index
- edge_attr
- batch

`pos` no forma parte del input directo de GINE.

## 5. Notebooks

### `prepare_aqsoldb_conformers.ipynb`

Responsable de preparar y persistir los conformers 3D de AqSolDB.

Debe:

1. Cargar las particiones oficiales de AqSolDB (`train_val` y `test`).
2. Conservar los identificadores, SMILES, targets y splits originales.
3. Generar moléculas RDKit a partir de los SMILES.
4. Añadir hidrógenos explícitos.
5. Generar varios conformers por molécula mediante ETKDG.
6. Optimizar los conformers utilizando un campo de fuerza definido.
7. Seleccionar el conformer optimizado de menor energía válida y finita.
8. Validar las coordenadas y la geometría 3D.
9. Registrar explícitamente las moléculas excluidas y sus causas.
10. Persistir los conformers seleccionados y sus metadatos.

Debe reutilizar las funciones existentes en `src/features/conformers.py`.

Salida principal:

- `data/conformers/aqsoldb/conformers.pkl`
- `data/conformers/aqsoldb/manifest.json`
- `data/conformers/aqsoldb/excluded.csv`

Cada registro válido debe contener:

- `mol_id`
- `smiles`
- `y`
- `split`
- `seed`
- `mol`
- `conf_id`

El campo `seed` representa la semilla utilizada para generar los conformers, no la semilla de entrenamiento.

El campo `conf_id` debe contener el identificador real del conformer seleccionado en RDKit.

El notebook no construye grafos, no normaliza features y no entrena modelos.

La generación de conformers es una etapa independiente y previa a la generación de grafos.

### `07_gnn_graph_generation.ipynb`

Debe:

1. cargar datos/conformeros;
2. definir `GNNConfig`;
3. construir un grafo de ejemplo;
4. mostrar shapes y esquema;
5. generar grafos;
6. registrar fallos;
7. guardar cache y manifest.

Salida principal: **grafos crudos**.

Cada grafo de AqSolDB conserva el `mol_id` original y el `row_id` único, copiado de `input_row_index` de `conformers.pkl`. El cache declara `row_id_policy="tdc_train_val_then_test_v1"`; los caches previos sin esta metadata no son compatibles con 08 y se regeneran a partir de los conformeros existentes. El índice se define antes de las exclusiones y no se modifica.

### `08_gnn_training.ipynb`

Debe:

1. cargar grafos;
2. recuperar split/seed de TDC sobre `train_val` original, asignar por SMILES como en XGBoost y seleccionar los `row_id` disponibles, preservando los IDs originales y excluidos;
3. ajustar normalizer con train;
4. crear DataLoaders;
5. instanciar modelo;
6. ejecutar training loop;
7. evaluar validation por época;
8. aplicar early stopping por MAE;
9. guardar best checkpoint y normalizer.

El notebook ofrece `SMOKE_MODE` (por defecto `True`): en smoke ejecuta solo la primera seed, hasta dos grafos de train y de validation y una época; ajusta el normalizer con el subconjunto de train, guarda y restaura el checkpoint en un directorio temporal, sin escribir artefactos experimentales. Con `SMOKE_MODE = False`, ejecuta todas las seeds sobre los scaffold splits completos disponibles, con la configuración experimental, inicialización independiente de RNG, DataLoaders, modelo y optimizador por seed, y persistencia y restauración según la sección 6.

Salida principal: **checkpoint por seed + historial**.

### `09_gnn_evaluation.ipynb`

Debe cargar checkpoints y normalizers, generar predicciones y métricas de
train/validation, conservar sus artefactos y presentar análisis individuales.
La comparación global de representaciones pertenece al notebook 10.

## 6. Persistencia

`experiment_id` será el identificador canónico de una configuración experimental G7. Debe utilizarse de forma consistente en todas las rutas de modelos y resultados.

La implementación centraliza `GNNConfig.g7_variant` y `get_experiment_id(config)`
en `src/gnn/config.py`. La etiqueta se deduce de `density_enabled` y
`curvature_enabled` y se añade al identificador de un nuevo experimento:
`gnn-g7-a-<sha256>`, `gnn-g7-b-<sha256>` o `gnn-g7-c-<sha256>`.
La parte SHA-256 conserva el hash de la configuración completa utilizada
anteriormente para `normalization=none`; los valores de `dg_kernel_configs`
siguen participando. Para políticas de normalización activas, la configuración
de filtrado (método y percentil) también se incluye en el hash experimental.
`get_experiment_id(config, legacy=True)` permite localizar experimentos
históricos `gnn-<sha256>` cuando se soliciten expresamente.

**El ID de cache `graph_config_id` no cambia**: se mantiene el SHA-256 de
`graph` + `atomic_features` para reutilizar sin migraciones los `graphs.pt`
ya generados. El cambio de kernel sigue generando un hash de grafo distinto.
Los notebooks 08 y 09 comparten la misma función de identificación para
checkpoint, rutas y validaciones.

La estructura de persistencia será:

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

Responsabilidades:

- `conformers.pkl` contiene los registros válidos de AqSolDB con sus moléculas RDKit y conformers seleccionados.
- `manifest.json` registra los parámetros utilizados para generar los conformers, la semilla, el campo de fuerza, el número de moléculas procesadas, válidas y excluidas, y la información necesaria para reproducir la generación.
- `excluded.csv` registra las moléculas excluidas y el motivo correspondiente.
- `graph_config_id` identifica de forma reproducible la configuración utilizada para construir los grafos crudos;
- `experiment_id` identifica una configuración experimental GNN;
- `<seed>` identifica una ejecución concreta de entrenamiento dentro del experimento;
- `model.pt` contiene los pesos del mejor modelo y la metadata mínima necesaria del checkpoint;
- `config.json` contiene la configuración completa del experimento;
- `normalizer.*` contiene exclusivamente las estadísticas ajustadas con train para ese seed;
- `history_seed_<seed>.csv` contiene el historial de entrenamiento por época;
- `metrics.csv` contiene las métricas resumidas de las ejecuciones del experimento;
- `train_predictions.csv` y `validation_predictions.csv` contienen las predicciones utilizadas posteriormente por `09_gnn_evaluation.ipynb`.

No se utilizarán alternativamente `<experiment>` y `<experiment_id>`: **`<experiment_id>` es el nombre canónico en toda la documentación y el código**.

## 7. Esquema común de comparación

Métricas:

```text
model_family
model_name
representation
variant
seed
split
n_samples
coverage
MAE
RMSE
R2
```

Predicciones:

```text
model_family
model_name
representation
variant
seed
split
row_id
smiles
y_true
y_pred
residual
```

`10_representation_comparison.ipynb` adapta las métricas clásicas y GNN disponibles para la comparación global.

## 8. Tests mínimos

Se cubrirán:

- configuración;
- atom features;
- edge modes;
- DG features;
- graph builder;
- cache;
- normalizer;
- forward/backward;
- batching;
- checkpoint roundtrip;
- traslación;
- rotación;
- permutación;
- smoke training;
- comparación de esquemas de resultados.

Los notebooks deben ejecutar correctamente desde kernel limpio en modo smoke.

## Comparación global G0–G7 (T17.1)

G1 representa el bloque conjunto G1+G2; no existe G2 independiente.
`10_representation_comparison.ipynb` consume métricas y metadatos ya
persistidos; `09` evalúa un único modelo GNN. El registro explícito identifica
fuentes y experimentos; los no configurados o ausentes se señalan, sin
sustituciones. Las métricas principales exigen las cuatro seeds 1–4. Las
salidas se guardan bajo `data/results/comparison/global/` junto a un manifest
con fuentes e identificadores. No se evalúan modelos ni se crean grafos.
