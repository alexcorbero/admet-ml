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
│   │   ├── dataset.py
│   │   ├── splits.py              # fase 17, previsto
│   │   ├── inference/             # fase 17, previsto
│   │   ├── applicability/         # fase 18, previsto
│   │   └── uncertainty/           # fase 19, previsto
│   │
│   └── models/
│       └── gnn.py
│
├── notebooks/
│   ├── prepare_conformers.ipynb
│   ├── 07_gnn_graph_generation.ipynb
│   ├── 08_gnn_training.ipynb
│   ├── 09_gnn_evaluation.ipynb
│   ├── 10_representation_comparison.ipynb
│   ├── 11_gnn_inference.ipynb     # previsto
│   ├── 12_gnn_applicability_domain.ipynb  # previsto
│   └── 13_gnn_uncertainty.ipynb   # previsto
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

Utilidades compartidas de generación, optimización, selección por conf_id real, conservación y validación de conformeros. La orquestación MMFF/UFF/fallback y la inspección legacy están centralizadas en este módulo. `validate_conformer_geometry` tiene una política más estricta y no debe sustituir la inspección legacy.

T16.1: `prepare_3d_molecule` devuelve el conformero único y su metadata o un fallo estructurado; `inspect_legacy_geometry` comprueba la geometría histórica. La API no depende de TDC, target, split ni GNN. El notebook conserva la gestión de filas, metadata y persistencia. La paridad con RDKit ha superado CI y el usuario ha aceptado la tarea.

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

T16.2 permite omitir `y` en `build_graph(mol, conf_id, config, ...)`: no crear el campo `y` si no existe target; validar shape, dtype y finitud cuando exista. Mantener el contrato de features, orden, graph_config_id y comportamiento supervisado. Los tests de integración han superado CI y el usuario ha aceptado la tarea.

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

No decide los scaffold splits. Los constructores de datasets admiten el modo explícito `target_key=None`, manteniendo el modo supervisado por defecto (`target_key="y"`) y rechazando targets ausentes o inválidos en este último. Los grafos sin target no se incorporan al cache experimental de AqSolDB.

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

El notebook reutiliza la API química de `src/features/conformers.py`; la paridad de T16.1 ha superado CI y el usuario ha aceptado la tarea.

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
2. recuperar split/seed de TDC sobre `train_val` original en legacy, asignar por SMILES como en XGBoost y seleccionar los `row_id` disponibles, preservando los IDs originales y excluidos; en fase 17 consumir además el manifest congelado calibrated_80_10_10 (sección 9);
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

## 9. Arquitectura prevista de las fases 17–19

Los siguientes contratos son diseño pendiente; no describen módulos ya implementados. Dependencias unidireccionales: splits -> config/metadata; inference -> config, conformers, graph_builder, normalizer, models; applicability -> metadata de train e inference para predicciones de tuning; uncertainty -> predicciones e indicadores AD. Los módulos de geometría, grafos y modelo no importan inference, applicability ni uncertainty. No dependencias circulares; schemas compartidos no importan notebooks. Los notebooks orquestan, no contienen la lógica central. Fase 20 queda fuera.

### 9.1. Configuración y splits (T17.1–T17.5)

`config.py`: configuración de protocolo explícita, default legacy; campos nuevos se omiten de serialización/hash históricos cuando legacy. Para calibrated_80_10_10, incorporar versión de protocolo, semilla externa, ratios, digest del manifest interno completo (que enlaza el manifest externo) y política de identidad en la identidad experimental (resolver ambos manifests antes de calcular ID definitivo). Este digest sustituye al digest externo usado por la primera integración de 08 y, por tanto, produce nuevos `experiment_id` calibrados; los artefactos previos se conservan en sus rutas, sin renombrar ni sobrescribirlos. Conservar formato y semántica `graph_config_id`; no migrar caché. Los IDs históricos prefijados y sin prefijo siguen localizables explícitamente.

`splits.py`: API de creación, validación, guardado y carga de manifest externo e interno, auditoría de identidad y selección por row_id. Entradas: filas originales TDC con SMILES y split, configuración y seeds; no targets para asignar. Salidas: listas ordenadas de row_id originales de development/tuning/calibration/test y train/validation por seed, tabla de identidad/scaffold, tamaños, desviaciones, huellas y auditorías; listas used/excluded resultantes de intersectar caché se persisten por experimento/seed. Validar disjunción, unión, grupos, semillas, reproducibilidad, procedencia, integridad de digest; parar si falta una partición o hay contaminación. Smoke usa solo subconjunto de train/validation y artefactos temporales, nunca se presenta como calibrable. Test se audita por identidad sin abrir targets; registrar el uso previo conocido y cualquier limitación.

T17.2 proporciona `build_external_split(train_val_rows, test_rows, ...)` con registros que exponen únicamente `row_id` y `smiles` al algoritmo; devuelve el manifest externo en memoria, sin guardar archivos ni generar splits internos. Ordena grupos por tamaño descendente y, en empate, SHA-256 de `42:<grupo>`; asigna cada grupo minimizando la suma de desviaciones absolutas respecto a los tamaños objetivo, con orden development/tuning/calibration para desempates y reserva de grupos para particiones vacías. Registra el digest de las filas originales sin targets, versión RDKit, asignaciones y auditoría de duplicados. El uso previo de test declarado por el llamador no se verifica automáticamente y nunca certifica por sí solo la independencia. La persistencia y el digest del manifest completo corresponden a T17.3.

T17.3 añade `build_internal_splits`, `validate_internal_manifest`, `save_internal_manifest`, `load_internal_manifest` e `intersect_internal_split_cache`. Cada seed 1–5 agrupa por el mismo scaffold/identidad dentro de development y usa tie-break SHA-256 de `<seed>:<grupo>` con el objetivo 87.5/12.5. El manifest interno vincula el digest del externo, fija asignaciones completas y valida disjunción, cobertura y aislamiento de grupos. La intersección con el cache solo devuelve filas usadas/excluidas por partición; no reasigna IDs. Guardar no sobrescribe un artefacto con contenido distinto. La validación también recalcula los metadatos moleculares externos a partir de SMILES, verifica el split oficial, identidades, grupos, duplicados, tamaños, desviaciones, auditoría y digest. `save_external_manifest` y `load_external_manifest` persisten y recuperan el manifest externo validado. `count_distinct_internal_splits` informa cuántas asignaciones de validación distintas hay entre las cinco seeds sin elegirlas por métricas.

08: parámetro SPLIT_PROTOCOL, legacy por defecto, nuevo protocolo con seeds 1–5; cargar manifest, no volver a asignar al excluir grafos. Ajustar normalizers y pesos con used_train y early stopping con used_validation. Guardar config, model.pt, normalizer.json, split_metadata.json, ID explícito del experimento fuente y procedencia de conformeros; checkpoint y metadata lateral deben coincidir. Registrar procedencia como verificada solo cuando estén disponibles y enlazados el graph manifest, el artefacto de conformeros y su manifest de preparación; si falta el origen, anotar la limitación sin impedir entrenamiento desde una caché legacy válida. Rechazar sobrescritura de artefactos existentes. Reentrenamientos reales A/B/C se ejecutarán con configuraciones históricas seleccionadas explícitamente por usuario, sin sobrescribir legacy.

La celda 5 conserva las validaciones semánticas fail-closed de las APIs públicas de carga, intersección y persistencia de manifests. Algunas auditorías químicas del manifest externo se repiten; reducirlas requiere una API compartida de manifests validados y queda fuera de esta tarea.

09: seleccionar protocolo, experimento y seeds explícitamente; legacy conserva seeds 0–4 por defecto y calibrated_80_10_10 usa seeds 1–5. Recuperar row_ids de metadata del checkpoint y verificarla contra el sidecar; para calibrated, cargar y validar los manifests congelados y confirmar que las seeds comparten ambos digests y asignaciones, sin volver a generar splits. Evaluar solo train/validation. El smoke evalúa hasta dos grafos por partición en una seed y guarda en un directorio temporal. 10: comparación histórica legacy (seeds 1–4); rechazar configs y resultados GNN calibrated, conservar las fuentes históricas y etiquetar procedencia. Evaluación del sistema calibrado corresponde a 13; no añadir sus métricas a la comparación legacy.

### 9.2. Inference (T17.6–T17.11)

- `inference/artifacts.py`: cargar experimento y seeds explícitas, validar checkpoint/config/normalizer/schema, identidad y procedencia de conformeros, comprobar huellas y metadatos. Reconstruir edge_dim y modelo desde esquema/artefactos; inicializar capas lazy de forma compatible con state_dict y exigir carga estricta. Cargar solo artefactos confiables, dispositivo configurable. No entrenar ni fit.
- `inference/preprocessing.py`: parsear SMILES sin cambiar química, reusar prepare_3d_molecule y build_graph sin y; devolver grafo crudo, metadata y fallo estructurado. Conformero/feature schema idéntico para miembros compatibles; validar parámetros históricos.
- `inference/schemas.py`: contratos tipados de referencia a artefactos, molécula preparada y resultado (input_id, input_smiles, canonical_smiles, status, experiment_id, seeds, per_seed_predictions, prediction_logS, metadata geométrica, warnings/errors). Fallo de artefactos global; fallo de molécula individual. No anticipar AD/UQ en esta fase.
- `inference/predictor.py`: MolecularPredictor.from_experiment(experiment_id, seeds, device, ...), predict(smiles), predict_many(smiles, batch_size, ...), y vía interna para grafos crudos cacheados de evaluación. Un solo grafo por molécula, copia transformada por seed, eval/no_grad, batching homogéneo y orden estable. Media aritmética; no ensemble parcial. Igualdad single/batch dentro de tolerancia, persistencia de predicciones con row_id y metadatos, nunca usar y en forward.
- `11_gnn_inference.ipynb`: consumir API, demostrar single/ensemble, entradas inválidas y batch; reproducir validation persistida, registrar tolerancia. Proveer predicciones de tuning para T18.6 con metadatos; calibration/test se reservan al flujo posterior.

### 9.3. Applicability (T18.1–T18.7)

- `applicability/schemas.py`: configuración versionada, contrato de proveedor AD y resultado tipado con método, score primario, indicadores por seed/agregados, vecinos/procedencia, categoría y disponibilidad; permitir futuro proveedor latente sin modificar predictor.
- `applicability/reference.py`: resolver used_train_row_ids y SMILES de fuente original verificada por seed, deduplicar por identidad, asociar huellas de checkpoints/partición/filas y política fingerprint; construir/persistir/cargar referencia sin incorporar otras particiones.
- `applicability/fingerprints.py`: Morgan binario y Tanimoto, búsqueda exacta top-k con desempate por identidad/row_id, k efectivo, invalidaciones explícitas; no nuevo entrenamiento.
- `applicability/domain.py`: calcular score por seed y agregaciones, fit de umbrales con tuning y transform sin ajuste, método/umbrales según spec 15, clasificación unknown ante falta de soporte. Un artefacto por combinación exacta y configuración AD.
- `12_gnn_applicability_domain.ipynb`: referencias, evaluación de tuning y persistencia de política; no usar test para selección. Los experimentos legacy sin tuning independiente solo ofrecen score continuo verificable.

### 9.4. Uncertainty (T19.1–T19.9)

- `uncertainty/schemas.py`: resultados tipados de desacuerdo, intervalos (nivel, método, límites, estado, n, supuestos), confianza (p0.5/p1.0, categoría, disponibilidad, procedencia).
- `uncertainty/ensemble.py`: estadísticas de predicciones finitas, std muestral solo M>=2; no hacer fit.
- `uncertainty/conformal.py`: score absoluto, cuantil de muestra finita, score normalizado y construcción de intervalos; no leer datos ni modelos directamente.
- `uncertainty/calibration.py`: orquestación de tablas de predicción por partición, escala positiva ajustada con tuning, calibración separada standard/adaptive, persistencia y validación de artefactos. Freeze de escala antes de sus scores de calibration; calibración nunca selecciona metodología. Usar representante por identidad según spec; registrar n efectivo y todas las exclusiones.
- `uncertainty/confidence.py`: estimador probabilístico de estratos de error, validación agrupada en tuning, categorías y serialización, transform sin fit. No usar cuantiles calibrados como features de entrenamiento. Si falla soporte, unknown.
- `13_gnn_uncertainty.ipynb`: ajuste sobre tuning, calibración sobre calibration, congelación verificable antes de evaluación final; gráficos y métricas de spec 16. No modificar pesos, normalizers, umbrales ni calibradores tras observar test. Separar artefactos por método y población.

### 9.5. Persistencia adicional

Rutas canónicas previstas (conservar las existentes de sección 6):

```text
data/splits/aqsoldb/<split_id>/manifest.json
data/splits/aqsoldb/<split_id>/assignments.csv
data/models/gnn/<experiment_id>/<seed>/split_metadata.json
data/models/gnn/<experiment_id>/<seed>/provenance.json
data/models/gnn/<experiment_id>/applicability/<ad_id>/reference_seed_<seed>.*
data/models/gnn/<experiment_id>/applicability/<ad_id>/<seed_set_id>/policy.json
data/models/gnn/<experiment_id>/uncertainty/<seed_set_id>/<calibration_id>/manifest.json
data/models/gnn/<experiment_id>/uncertainty/<seed_set_id>/<calibration_id>/standard.json
data/models/gnn/<experiment_id>/uncertainty/<seed_set_id>/<calibration_id>/adaptive.json
data/models/gnn/<experiment_id>/uncertainty/<seed_set_id>/<calibration_id>/confidence.*
data/results/gnn/<experiment_id>/inference/<seed_set_id>/
data/results/gnn/<experiment_id>/applicability/<ad_id>/<seed_set_id>/
data/results/gnn/<experiment_id>/uncertainty/<seed_set_id>/<calibration_id>/
```

IDs versionados derivados de contenido/configuración canónica: split_id de datos y política de asignación, seed_set_id de seeds únicas ordenadas, ad_id de configuración y referencias, calibration_id de predictor exacto, configuración AD, escala/score y datos de ajuste/calibración. Vincular huellas de config/model.pt/normalizer.json, versión de esquema, RDKit, código/política conformeros, manifest y listas efectivas. Validar al cargar; no aceptar igualdad solo por nombre de carpeta. No sobrescribir si cambia contenido. Guardar resultados con status, cobertura, exclusiones, denominadores y procedencia. Nuevos artefactos de AD/UQ no modifican experiment_id ni graph_config_id.

### 9.6. Verificaciones

Tests unitarios, integración y CI con RDKit/Torch/PyG reales: invariantes de split y control de leakage/duplicados, hash legacy inalterado, roundtrip de manifests, smoke ambos protocolos, incompatibilidades de artefactos, paridad de predicción, batch/error, fingerprints y vecinos exactos, umbrales sin leakage, cuantiles finitos y casos pequeños, escalas positivas, intervalos anidados, probabilidad monotónica, unknown, persistencia y rechazo de combinaciones incompatibles. Tests sintéticos no sustituyen reentrenamiento real, revisión de cobertura y evidencia de evaluación independiente; registrar las comprobaciones del usuario con artefactos reales. No evaluar test durante CI/smoke.
