# Especificación G7 — GNN molecular 3D

## 1. Objetivo

Implementar desde cero una **Graph Neural Network molecular 3D** para predecir propiedades ADMET. La primera aplicación será la predicción de solubilidad acuosa (`logS`) sobre `Solubility_AqSolDB`.

Cada molécula se representa mediante un grafo construido a partir de un conformero 3D:

- nodos = átomos;
- aristas = enlaces químicos y/o vecinos espaciales;
- nodos = química local + densidad/curvatura opcional;
- aristas = química de enlace + geometría 3D;
- message passing = aprendizaje de la representación;
- pooling = embedding molecular;
- readout = predicción escalar.

El encoder debe exponer `encode()` para poder reutilizar el embedding molecular en futuras arquitecturas de fusión con descriptores globales.

La fusión mediante Transformer/attention queda fuera de G7.

## 2. Datos y conformeros

Para AqSolDB, cada registro experimental conserva `input_row_index` (origen de `row_id`), `mol_id`, SMILES original, target `y`, split oficial, semilla de conformeros, `Chem.Mol` y `conf_id` real. La fila se identifica antes de excluir moléculas. Una molécula nueva solo requiere una entrada química SMILES; no necesita target, split ni identificadores TDC.

### 2.1. Política de conformeros vigente

La política histórica de comparabilidad con `03_feature_engineering.ipynb` está implementada en `notebooks/prepare_conformers.ipynb`. Se utiliza un único conformero por molécula.

- ETKDGv3: cinco conformeros solicitados (el pruning puede reducir el número efectivo), seed fija 42 por molécula en AqSolDB, RMS pruning 0.5 Å, un hilo de embedding e hidrógenos explícitos mediante `Chem.AddHs`.
- Optimización de hasta 200 iteraciones, `numThreads=0` (todos los hilos disponibles).
- MMFF si dispone de parámetros para toda la molécula; UFF solo si MMFF no dispone de parámetros y UFF sí.
- Seleccionar el resultado convergido (status 0) de menor energía finita, conservando la correspondencia `conf_ids[i] ↔ optimization_results[i]` y devolviendo el `conf_id` real de RDKit.
- Si el campo de fuerza aplicable no produce resultados convergidos de energía finita, o no hay parámetros de ninguno de los campos, seleccionar `conf_ids[0]`. No intentar UFF tras falta de convergencia de MMFF. Registrar `ETKDG_fallback`, campo de fuerza intentado, `force_field=null`, `energy=null` y motivo del fallback. Como la optimización histórica actúa in situ, este fallback no garantiza coordenadas ETKDG originales sin optimizar; no restaurarlas ni afirmar convergencia.
- Política geométrica `legacy`: excluir coordenadas ausentes, vacías, mal dimensionadas o no finitas y distancias no finitas. Conservar con advertencia `single_atom` los monoátomos y con `close_atom_pair` los pares a menos de 0.05 Å; permitir geometrías planares. No corregir geometrías artificialmente ni eliminar fragmentos. Las distancias entre fragmentos desconectados pueden ser artificiales.
- Conservar exactamente un conformero, su `conf_id` real, el método, energía, fallback y advertencias. Registrar las excepciones de generación/optimización/validación y las exclusiones con etapa y motivo. No añadir, eliminar ni reordenar átomos después de fijar la geometría.

Todos los cálculos posteriores (pos, distancias, aristas, densidad y curvatura) utilizan la misma molécula con hidrógenos explícitos y el mismo `conf_id`. El target no interviene en la preparación química. El notebook conserva las particiones oficiales, el orden original y los metadatos de preparación.

### 2.2. API compartida (T16.1, pendiente de validación RDKit)

La política está centralizada en `src/features/conformers.py` y se reutiliza desde el notebook; podrá utilizarse posteriormente en inferencia. La API química recibe una molécula RDKit y parámetros explícitos; devuelve la molécula con un único conformero, conf_id real y metadata de método, energía, fallback y advertencias, o un fallo explícito. No requiere target ni split. La política estricta de `validate_conformer_geometry` no sustituye a la inspección legacy. No modificar la política histórica ni regenerar caches como efecto del refactor.

## 3. Representación del grafo

### 3.1. Nodos

Cada átomo RDKit corresponde a un nodo.

Se almacenará:

```text
z       número atómico
x_chem  features químicas locales
x_dg    densidad/curvatura opcional
x       concatenación usada por el modelo
pos     coordenadas 3D
```

Features químicas iniciales:

- carga formal;
- grado respecto a átomos pesados;
- H asociados;
- masa atómica;
- aromaticidad;
- pertenencia a anillo;
- hibridación one-hot;
- quiralidad/CIP one-hot.

El número atómico se conserva en `z` y se procesa mediante embedding.

No se repetirán descriptores moleculares globales como MolWt, LogP o TPSA en cada nodo.

### 3.2. Densidad y geometría diferencial

G7 podrá utilizar las formulaciones locales de G6 **antes de la agregación molecular**.

Por átomo y canal fuente se podrán incluir:

- `rho`;
- `H`;
- `K`;
- `kappa_min`;
- `kappa_max`;
- máscara de validez.

Las curvaturas inválidas usarán valor neutro + máscara explícita.

No se usarán estadísticas moleculares G6 (`mean`, `std`, cuantiles, etc.) como node features.

Kernels admitidos:

- `exponential`;
- `lorentz`.

La transformación numérica de las features continuas DG es configurable:

- `identity`;
- `signed_log1p`, aplicada como `sign(x) * log1p(abs(x))`.

La transformación se aplica a `rho` y a las curvaturas, pero no a la máscara
binaria `curvature_valid`.

### 3.3. Aristas

Modos soportados:

- `covalent`;
- `radius`;
- `hybrid`.

El modo principal será `hybrid`.

Requisitos:

- aristas bidireccionales;
- sin duplicados;
- sin self-loops;
- los enlaces RDKit se conservan en `hybrid`;
- los vecinos espaciales se determinan por cutoff configurable.

Features de arista:

- `is_bonded`;
- tipo de enlace one-hot;
- aromaticidad;
- conjugación;
- pertenencia a anillo;
- distancia 3D;
- Gaussian RBF de la distancia.

La representación base de aristas no utiliza kernels exponential/Lorentz.

Los kernels exponential/Lorentz se reservan para las features locales de
densidad y geometría diferencial de los nodos.

## 4. Objeto PyTorch Geometric

La construcción debe producir:

```python
Data(
    z=...,          # [N]
    x=...,          # [N, F_node]
    x_chem=...,     # [N, F_chem]
    x_dg=...,       # [N, F_dg]
    pos=...,        # [N, 3]
    edge_index=..., # [2, E]
    edge_attr=...,  # [E, F_edge]
    y=...,          # [1], solo en grafos con target
)
```

`y` es obligatorio en los grafos supervisados de AqSolDB (shape (1,), float32 y finito). Actualmente `build_graph()` lo exige. T16.2 ampliará el constructor: cuando no exista target, `Data.y` estará ausente, sin valor ficticio. Los constructores de datasets mantendrán el modo supervisado por defecto y permitirán `target_key=None` explícitamente. Las features y su esquema serán idénticos con o sin target. Los grafos sin target no se incorporan al cache experimental de AqSolDB.

Metadatos:

- `smiles`;
- `mol_id` (Drug_ID original de TDC, no necesariamente único);
- `conf_id`;
- `row_id` (obligatorio en el cache G7 de AqSolDB; identificador entero único del registro experimental).

Para AqSolDB, `row_id` es el `input_row_index` del artefacto de conformeros: posición original de la fila en la concatenación de las particiones oficiales `train_val` y `test` de TDC, antes de excluir moléculas. No se renumera tras las exclusiones. Se conservan las observaciones con nombres repetidos; no se usa `mol_id` como clave única. Los scaffold splits se obtienen de TDC sobre los datos originales y, como en G0–G6, se asignan por SMILES original dentro de `train_val`; posteriormente se intersectan sus `row_id` con el cache disponible. Se registran los IDs ausentes y se rechazan solapamientos. `row_id` es metadata, no una feature.

Para moléculas nuevas no se exige `row_id` ni `mol_id` de AqSolDB. Los identificadores externos opcionales son metadata, nunca features.

Los nombres y el orden de las features deben poder recuperarse programáticamente.

## 5. Normalización

La normalización se ajustará **solo con train**.

No se normalizarán:

- `z`;
- one-hot;
- flags binarios;
- máscaras de validez.

Las features continuas podrán estandarizarse según configuración.

Las curvaturas inválidas deben seguir siendo distinguibles después de normalizar.

El normalizer debe guardarse junto al checkpoint correspondiente.

### Filtrado opcional de curvaturas extremas (T13.1)

`NormalizationConfig.curvature_outlier_policy` permite `none` (por defecto)
o `train_quantile_mask`. Para la segunda opción, cada seed aprende **solo
con train** los percentiles `curvature_outlier_quantile` de `abs(H)` y
`abs(K)` entre las observaciones válidas de cada canal DG. Cuando hay menos
de 100 observaciones válidas en el canal no se aplica filtrado a ese canal.
Una observación se excluye si `abs(H)` o `abs(K)` supera su umbral;
entonces sus cuatro curvaturas (`H`, `K`, `kappa_min`, `kappa_max`)
se sustituyen por cero y la máscara efectiva `curvature_valid` se desactiva.
El valor de `rho` y los grafos crudos no cambian. Las estadísticas de las
cuatro curvaturas se ajustan solo con los valores retenidos. Los mismos
umbrales aprendidos se aplican sin reajuste en train, validation e inference.
Los umbrales deben persistirse en `normalizer.json` y validarse al cargar.

La política y el percentil forman parte del `experiment_id`; **no** del
`graph_config_id`. La política `none` debe conservar el hash, la
serialización y el normalizador históricos. No se eliminarán moléculas.


### Compatibilidad histórica de la ablación H/K (dentro de T14.1)

`NormalizationConfig.curvature_feature_set` selecciona `all` (por defecto)
o `hk`. La opción `hk` requiere curvaturas activadas; conserva en el grafo
**transformado** `rho`, `H`, `K` y `curvature_valid` por canal,
excluyendo `kappa_min` y `kappa_max` de la entrada del modelo. Los grafos
crudos, su `graph_config_id`, las máscaras y las estadísticas de densidad
no cambian. Las estadísticas H/K se ajustan solo con train y la selección se
aplica también en validation/evaluación al cargar el normalizador guardado.

Para 12 canales DG y 20 features químicas, `x_dg` contiene 48 columnas
(`rho,H,K,curvature_valid` × 12), y `x` contiene 68. La política
`curvature_outlier_policy=none` se mantiene para esta ablación: no se mezcla
el filtrado P99.9 con el cambio de representación. La elección `hk` forma
parte del `experiment_id`, pero no del `graph_config_id`. La opción `all`
debe conservar los IDs y artefactos `config.json`/`normalizer.json` anteriores.

### Selección configurable DG (T14.1)

`NormalizationConfig.dg_features` selecciona cualquier subconjunto de `rho`,
`H`, `K`, `kmin` y `kmax`, incluido el vacío, para todos los canales G7-C.
La máscara por canal se conserva si se selecciona alguna curvatura. La
selección se proyecta después de normalizar; solo se ajustan estadísticas de
columnas conservadas y las políticas de outliers siguen usando H/K crudos.
El conjunto completo conserva el comportamiento e IDs históricos; la selección
`rho,H,K` corresponde a la ablación histórica `hk`. Los demás subconjuntos
se registran en la configuración y el normalizador, distinguen experimentos
y reutilizan los grafos crudos y su `graph_config_id`. En el notebook 08 se
configura mediante `DG_FEATURES`.

### Selección de elementos fuente de curvatura (T14.2)

`NormalizationConfig.curvature_source_elements` selecciona canales fuente del
vocabulario configurado, incluido el canal `Other`; `None` conserva todos.
Se aplica a las curvaturas y sus máscaras después de normalizar, sin filtrar
`rho`. El orden se canonicaliza según el esquema crudo y seleccionar todos los
canales equivale a `None`. Los subconjuntos, incluido el vacío, se registran en
el experimento y normalizador; no cambian `graph_config_id` ni los grafos. Los
umbrales de outliers, si se activan, se ajustan solo para máscaras conservadas,
con los mismos criterios conjuntos H/K. Las configuraciones históricas siguen
siendo legibles. Los notebooks 08 y 09 exponen la misma selección.

## 6. Modelo

La primera arquitectura será una **GNN de message passing sensible a `edge_attr`**, usando GINE como baseline inicial.

Debe incluir:

1. embedding de `z`;
2. encoder de nodo;
3. varias capas de message passing;
4. uso explícito de `edge_index` y `edge_attr`;
5. activación y normalización;
6. residuals configurables;
7. dropout;
8. pooling molecular;
9. readout escalar.

API obligatoria:

```python
encode(data) -> graph_embedding
forward(data) -> prediction
```

`pos` se conserva en `Data` como geometría molecular y para la
construcción/verificación de features geométricas, pero no se concatena
directamente con `x` ni se introduce como coordenadas cartesianas en GINE.

La información 3D llega al modelo mediante features invariantes derivadas
de la geometría, como distancias, Gaussian RBF, densidad y curvatura.

## 7. Flujo experimental

### `prepare_conformers.ipynb`

Prepara y persiste un conformero por registro según la sección 2, con manifest y exclusiones. No construye grafos, normaliza ni entrena. T16.1 centraliza la política química compartida sin alterar este flujo; queda pendiente la validación con RDKit.

### `07_gnn_graph_generation.ipynb`

Responsable de:

- construir grafos;
- validarlos;
- contabilizar fallos;
- guardar grafos crudos y metadata.

No normaliza ni entrena.

### `08_gnn_training.ipynb`

Responsable de:

- cargar grafos;
- recuperar los scaffold splits TDC para las seeds oficiales 1–5, con partición y normalizador propios por seed;
- ajustar el normalizer solo con train;
- crear DataLoaders;
- entrenar;
- aplicar early stopping;
- seleccionar por validation MAE;
- guardar checkpoint, normalizer e historial.

Losses permitidas:

- Huber;
- MAE;
- MSE como ablation.

### `09_gnn_evaluation.ipynb`

Responsable de:

- cargar el mejor checkpoint;
- generar predicciones de train y validation;
- calcular MAE, RMSE y R²;
- analizar cobertura y residuals;
- conservar análisis individuales del modelo.

### `10_representation_comparison.ipynb` (T15.1)

Recoge métricas ya calculadas de G0, G1, G3–G6 y G7 para comparar validation en las
seeds 1–4, con selección explícita de experimentos y cobertura nativa. G1
contiene el bloque conjunto G1+G2; no se trata G2 como experimento independiente.
Registra procedencia y ausencias; las medias principales requieren las cuatro
seeds. Las comparaciones nativas pueden usar distintas poblaciones y no
prueban equivalencia de observaciones.

## 8. Comparación con ML clásico

La comparación incluirá cuando exista resultado compatible:

- XGBoost;
- G7-A;
- G7-B;
- G7-C.

Esquema mínimo de métricas:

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

Esquema mínimo de predicciones:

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

Una comparación directa requiere:

- mismo target;
- mismo seed;
- mismo scaffold split;
- mismas definiciones de métricas.

Si la cobertura difiere, se mostrarán:

1. métricas nativas de cada modelo;
2. métricas sobre la intersección común de moléculas.

Las comparaciones principales entre seeds usarán además diferencias emparejadas.

## 9. Ablations

| Experimento | Química | 3D | Densidad | Curvatura |
| --- | :---: | :---: | :---: | :---: |
| G7-A | ✓ | ✓ | — | — |
| G7-B | ✓ | ✓ | ✓ | — |
| G7-C | ✓ | ✓ | ✓ | ✓ |

La comparación clave será G7-B vs G7-C.

## 10. Corrección y reproducibilidad

Se comprobará:

- correspondencia nodo ↔ átomo RDKit;
- coherencia de shapes y dtypes;
- ausencia de NaN/Inf;
- invariancia a traslación;
- invariancia a rotación;
- invariancia a permutación coherente del grafo;
- bidireccionalidad y ausencia de duplicados;
- batching PyG;
- reproducibilidad por seed;
- ausencia de leakage.

Train se utiliza para ajustar pesos y normalización.

Validation se utiliza para early stopping y comparación de configuraciones.

Test, cuando se incorpore a la evaluación final, no se usará para seleccionar hiperparámetros.

## 11. Cache y persistencia

Los grafos crudos podrán cachearse por configuración.

El cache debe identificar al menos:

- esquema de features;
- política de H;
- conformero;
- cutoff;
- configuración RBF de aristas;
- configuración de densidad/DG, incluidos kernel, orden y escalas cuando estén activados.

Los grafos crudos no incluirán normalización dependiente del split.

### Identificación de variantes experimentales (T12.1)

La variante se deriva de las features de nodo habilitadas:

- `G7-A`: sin densidad ni curvatura;
- `G7-B`: densidad activada, curvatura desactivada;
- `G7-C`: densidad y curvatura activadas.

El `graph_config_id` seguirá siendo el SHA-256 puro de la configuración
que determina el grafo: **no se modifica** su formato ni la ubicación de los
caches históricos. El `experiment_id` de las nuevas ejecuciones será
`gnn-g7-a-<sha256>`, `gnn-g7-b-<sha256>` o `gnn-g7-c-<sha256>`, según
corresponda. El digest completo procede de la configuración experimental
serializada (incluidos parámetros de kernels, modelo y entrenamiento);
la etiqueta solo facilita la lectura y nunca sustituye al hash.

Los identificadores anteriores `gnn-<sha256>` podrán reconocerse para
consultar resultados históricos, sin renombrar ni sobrescribir sus carpetas.

Artefactos mínimos de una ejecución:

- model.pt
- config.json
- normalizer.*
- history.csv
- metadata del split/seed

model.pt contiene:
- model_state_dict
- best_epoch
- best_validation_mae

history.csv contiene:
- epoch
- train_loss
- train_mae
- validation_loss
- validation_mae

data/conformers/aqsoldb/conformers.pkl

Esquema obligatorio por registro:
- mol_id
- smiles
- y
- split
- seed
- mol
- conf_id
- input_row_index
- metadata de método, campo de fuerza utilizado/intento, energía, fallback, advertencias geométricas y contadores atómicos.

Registro de exclusiones:

Un archivo independiente con el identificador de la molécula y el motivo de exclusión.

## 12. Criterios de aceptación

G7 se considera funcionalmente implementado cuando:

1. una molécula 3D válida se convierte de forma determinista en `Data`;
2. las features tienen esquema fijo y coherente;
3. los fallos de molécula/conformero se gestionan explícitamente;
4. los tres modos de arista funcionan;
5. densidad y curvatura se pueden activar/desactivar;
6. la normalización usa solo train;
7. el modelo realiza message passing usando `edge_attr`;
8. `encode()` devuelve un embedding molecular;
9. `08_gnn_training` guarda el mejor checkpoint por validation MAE;
10. `09_gnn_evaluation` calcula métricas de train/validation;
11. G7-A/B/C se comparan sobre los mismos splits;
12. la comparación con ML clásico controla seed, split y cobertura;
13. pasan las pruebas geométricas y de integración.

No se exige un umbral concreto de MAE para considerar correcto el software.

## 13. Fuera de alcance

- Transformer de fusión con descriptores globales;
- multi-conformer;
- GNNs equivariantes E(3)/SE(3);
- pretraining;
- multi-task ADMET;
- modelos generativos;
- optimización extensa de hiperparámetros.
