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
│   ├── features/                  # G0–G6 y utilidades compartidas
│   │   └── conformers.py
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
│   ├── prepare_conformers.ipynb
│   ├── 07_gnn_graph_generation.ipynb
│   ├── 08_gnn_training.ipynb
│   ├── 09_gnn_evaluation.ipynb
│   └── 10_representation_comparison.ipynb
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
        prepare_conformers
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
      Select lowest converged finite energy
       or explicit first-conformer fallback
                     │
                     ▼
        Inspect geometry (legacy policy)
                     │
              ┌──────┴──────┐
              ▼             ▼
     Valid mols (+ warnings)   Excluded mols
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
          10_representation_comparison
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

### `src/features/conformers.py`

Utilidades compartidas de generación, optimización, selección por conf_id real, conservación y validación de conformeros. Actualmente la orquestación MMFF/UFF/fallback y la inspección legacy residen en `prepare_conformers.ipynb`. `validate_conformer_geometry` tiene una política más estricta y no debe sustituir la inspección legacy.

T16.1 (pendiente): extraer la política completa descrita en spec `2 a una API química compartida, sin dependencias de TDC, target, split ni GNN. El notebook conserva la gestión de filas, metadata y persistencia. Verificar paridad, incluyendo el comportamiento in situ de optimización y fallback.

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

Responsabilidad: componer un `torch_geometric.data.Data` a partir del conformero preparado, sin generar geometrías ni ajustar scalers.

Actualmente `build_graph(mol, conf_id, config, y, ...)` exige target. T16.2 (pendiente) permitirá omitirlo: no crear `Data.y` si no existe target; validar shape, dtype y finitud cuando exista. Mantener el contrato de features, orden, graph_config_id y comportamiento supervisado.

### `normalizer.py`

API esperada:

```python
GraphFeatureNormalizer.from_config(config)
fit(train_graphs)
transform_graph(graph)
transform_graphs(graphs)
```

Responsabilidad: normalización ajustada exclusivamente con train.

T13.1: el normalizador admite `none` y `train_quantile_mask`.
La configuración de normalización pertenece al experimento (no a la caché).
En modo filtrado, `fit` aprende umbrales por canal sobre `abs(H)` y
`abs(K)` en train (mínimo 100 observaciones válidas) y excluye conjuntamente
las cuatro curvaturas de un canal cuando alguno excede su umbral.
`transform_graph` conserva los tensores de entrada, actualiza la máscara
`curvature_valid` efectiva y deja ceros neutros en los valores descartados.
`normalizer.json` v2 persiste los umbrales; v1 sigue siendo legible para
la política histórica `none`.


Compatibilidad histórica H/K (T14.1): el normalizador puede proyectar las características DG crudas (6
columnas por canal) a la vista de entrada `hk` (4 columnas: densidad,
H, K, máscara), eliminando ambas curvaturas principales **después** de
normalizar. `fit` no ajusta estadísticas de columnas descartadas.
La proyección reconstruye `x = concat(x_chem, x_dg)` y deja el grafo crudo
sin modificar. La configuración seleccionada se verifica al cargar
`normalizer.json`: `all` conserva formatos v1/v2, mientras `hk` usa v3
para identificar explícitamente la selección. Los modelos GINE consumen
las dimensiones resultantes mediante el encoder dinámico.

T14.1 generaliza la proyección a subconjuntos DG arbitrarios. Los nombres se
resuelven sobre el esquema crudo y en su orden original; las máscaras se
retienen solo si hay curvaturas seleccionadas. La selección vacía también
reconstruye `x` y `x_dg`. El normalizador v4 persiste y valida las selecciones
nuevas; las opciones históricas `all` y `hk` mantienen sus formatos e IDs.
El filtrado opcional de outliers conserva sus umbrales y criterios originales.

T14.2 restringe en la misma proyección las curvaturas y máscaras por canal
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

No decide los scaffold splits. Actualmente los constructores de datasets exigen target. T16.2 añadirá el modo explícito `target_key=None`, manteniendo el modo supervisado por defecto (`target_key="y"`) y rechazando targets ausentes o inválidos en este último. Los grafos sin target no se incorporan al cache experimental de AqSolDB.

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

### `prepare_conformers.ipynb`

Prepara y persiste conformeros de las particiones oficiales TDC, sin alterar sus filas, SMILES, targets ni splits. Política histórica vigente (spec `2):

- ETKDGv3: cinco conformeros solicitados (el pruning puede reducir el número efectivo), seed fija 42 por molécula en AqSolDB, RMS pruning 0.5 Å, un hilo de embedding e hidrógenos explícitos mediante `Chem.AddHs`.
- Optimización de hasta 200 iteraciones, `numThreads=0` (todos los hilos disponibles).
- MMFF si dispone de parámetros para toda la molécula; UFF solo si MMFF no dispone de parámetros y UFF sí.
- Seleccionar el resultado convergido (status 0) de menor energía finita, conservando la correspondencia `conf_ids[i] ↔ optimization_results[i]` y devolviendo el `conf_id` real de RDKit.
- Si el campo de fuerza aplicable no produce resultados convergidos de energía finita, o no hay parámetros de ninguno de los campos, seleccionar `conf_ids[0]`. No intentar UFF tras falta de convergencia de MMFF. Registrar `ETKDG_fallback`, campo de fuerza intentado, `force_field=null`, `energy=null` y motivo del fallback. Como la optimización histórica actúa in situ, este fallback no garantiza coordenadas ETKDG originales sin optimizar; no restaurarlas ni afirmar convergencia.
- Política geométrica `legacy`: excluir coordenadas ausentes, vacías, mal dimensionadas o no finitas y distancias no finitas. Conservar con advertencia `single_atom` los monoátomos y con `close_atom_pair` los pares a menos de 0.05 Å; permitir geometrías planares. No corregir geometrías artificialmente ni eliminar fragmentos. Las distancias entre fragmentos desconectados pueden ser artificiales.
- Conservar exactamente un conformero, su `conf_id` real, el método, energía, fallback y advertencias. Registrar las excepciones de generación/optimización/validación y las exclusiones con etapa y motivo. No añadir, eliminar ni reordenar átomos después de fijar la geometría.

El notebook reutiliza funciones auxiliares de `src/features/conformers.py` y aún contiene la orquestación química. T16.1 la centralizará manteniendo el comportamiento.

Salidas: `data/conformers/aqsoldb/conformers.pkl`, `manifest.json` y `excluded.csv`. Cada registro conserva `input_row_index`, `mol_id`, `smiles`, `y`, `split`, `seed`, `mol`, `conf_id`, método, campo de fuerza, energía, fallback, advertencias y contadores atómicos. La seed de conformeros es distinta de las seeds de entrenamiento. No construye grafos, normaliza ni entrena.

### `07_gnn_graph_generation.ipynb`

Debe:

1. cargar datos/conformeros;
2. definir `GNNConfig`;
3. construir un grafo de ejemplo;
4. mostrar shapes y esquema;
5. generar grafos;
6. registrar fallos;
7. guardar cache y manifest.

Salida principal: **grafos crudos supervisados de AqSolDB**, con target experimental obligatorio. T16.2 no altera este flujo ni sus caches.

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

El notebook ofrece `SMOKE_MODE` (actualmente `False` en el notebook): en smoke ejecuta solo la primera seed, hasta dos grafos de train y de validation y una época; ajusta el normalizer con el subconjunto de train, guarda y restaura el checkpoint en un directorio temporal, sin escribir artefactos experimentales. Con `SMOKE_MODE = False`, ejecuta las seeds oficiales 1–5 sobre sus respectivos scaffold splits completos disponibles, con la configuración experimental, inicialización independiente de RNG, DataLoaders, modelo y optimizador por seed, y persistencia y restauración según la sección 6.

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
├── split_metadata.json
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

## Comparación global G0–G7 (T15.1)

G1 representa el bloque conjunto G1+G2; no existe G2 independiente.
`10_representation_comparison.ipynb` consume métricas y metadatos ya
persistidos; `09` evalúa un único modelo GNN. El registro explícito identifica
fuentes y experimentos; los no configurados o ausentes se señalan, sin
sustituciones. Las métricas principales exigen las cuatro seeds 1–4. Las
salidas se guardan bajo `data/results/comparison/global/` junto a un manifest
con fuentes e identificadores. No se evalúan modelos ni se crean grafos.
