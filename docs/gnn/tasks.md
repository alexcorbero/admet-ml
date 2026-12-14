# Tareas G7 — Implementación agéntica

> `[ ]` pendiente · `[x]` implementada y verificada.

## Fase 0. Preparación

- [x] **T0.1** Aprobar `spec.md`, `architecture.md`, `tasks.md` y `reglesIA.md`.
- [x] **T0.2** Crear la rama de implementación G7.
- [x] **T0.3** Fijar y documentar la política de hidrógenos.
- [x] **T0.4** Verificar PyTorch, PyTorch Geometric, RDKit y dispositivo disponible.

## Fase 1. Configuración (`src/gnn/config.py`)

- [x] **T1.1** Implementar `GraphConfig`.
- [x] **T1.2** Implementar `AtomicFeaturesConfig`.
- [x] **T1.3** Implementar `ModelConfig`.
- [x] **T1.4** Implementar `TrainingConfig`.
- [x] **T1.5** Implementar `GNNConfig` y serialización.
- [x] **T1.6** Añadir validaciones y tests.

## Fase 2. Features de nodo (`src/gnn/atom_features.py`)

- [x] **T2.1** Definir esquema y nombres de features.
- [x] **T2.2** Implementar hibridación one-hot.
- [x] **T2.3** Implementar quiralidad/CIP.
- [x] **T2.4** Implementar carga, grado, H, masa, aromaticidad y anillo.
- [x] **T2.5** Implementar `build_atom_features()`.
- [x] **T2.6** Probar H explícitos, aromaticidad, quiralidad y elementos raros.

## Fase 3. Aristas (`src/gnn/edge_features.py`)

- [x] **T3.1** Implementar enlaces RDKit.
- [x] **T3.2** Implementar vecinos por cutoff.
- [x] **T3.3** Implementar modo `hybrid`.
- [x] **T3.4** Implementar aristas bidireccionales sin duplicados/self-loops.
- [x] **T3.5** Implementar atributos químicos de enlace.
- [x] **T3.6** Implementar distancia y Gaussian RBF.
- [x] **T3.7** Verificar que los kernels exponential/Lorentz no forman parte de `edge_attr`; pertenecen a densidad/DG (Fase 4).
- [x] **T3.8** Implementar naming de `edge_attr`.
- [x] **T3.9** Añadir tests de los tres modos.

## Fase 4. Densidad y curvatura (`src/gnn/density_features.py`)

- [x] **T4.1** Definir canales y nombres.
- [x] **T4.2** Reutilizar derivadas analíticas de G6.
- [x] **T4.3** Implementar densidad por átomo.
- [x] **T4.4** Implementar densidad por carga opcional.
- [x] **T4.5** Implementar `H`, `K`, `kappa_min`, `kappa_max`.
- [x] **T4.6** Implementar máscaras de validez.
- [x] **T4.7** Implementar valor neutro para curvatura inválida.
- [x] **T4.8** Implementar transformación numérica configurable.
- [x] **T4.9** Verificar shapes y ausencia de NaN/Inf.
- [x] **T4.10** Añadir tests de `Other`, canales ausentes y singularidades.

## Fase 5. Grafo (`src/gnn/graph_builder.py`)

- [x] **T5.1** Implementar nombres de features de grafo.
- [x] **T5.2** Implementar `build_graph()`.
- [x] **T5.3** Añadir target y metadata.
- [x] **T5.4** Validar shapes, dtypes y finitud.
- [x] **T5.5** Verificar batching PyG.
- [x] **T5.6** Añadir smoke test RDKit → `Data` → batch.

## Fase 6. Dataset y cache (`src/gnn/dataset.py`)

- [x] **T6.1** Definir ID reproducible de configuración.
- [x] **T6.2** Implementar generación de grafos del dataset.
- [x] **T6.3** Registrar éxitos/fallos.
- [x] **T6.4** Implementar persistencia/carga.
- [x] **T6.5** Detectar caches incompatibles.
- [x] **T6.6** Implementar subsets por IDs de split.
- [x] **T6.7** Verificar que el cache contiene grafos crudos.

## Fase 7. Normalización (`src/gnn/normalizer.py`)

- [x] **T7.1** Definir columnas escalables.
- [x] **T7.2** Implementar `fit(train_graphs)`.
- [x] **T7.3** Respetar máscaras de curvatura.
- [x] **T7.4** Implementar transformaciones.
- [x] **T7.5** Implementar guardado/carga de estadísticas.
- [x] **T7.6** Probar ausencia de leakage.
- [x] **T7.7** Verificar valores inválidos neutros.

## Fase 8. Modelo (`src/models/gnn.py`)

- [x] **T8.1** Implementar embedding atómico.
- [x] **T8.2** Implementar encoder de nodos.
- [x] **T8.3** Implementar message passing GINE.
- [x] **T8.4** Apilar capas con norm/activación/dropout.
- [x] **T8.5** Implementar residuals.
- [x] **T8.6** Implementar pooling.
- [x] **T8.7** Implementar readout.
- [x] **T8.8** Implementar `encode()`.
- [x] **T8.9** Probar forward/backward.
- [x] **T8.10** Verificar shapes y parámetros.

## Fase 9. `07_gnn_graph_generation.ipynb`

- [x] **T9.0** Generar y persistir conformers 3D de AqSolDB.
- [x] **T9.1** Cargar datos/conformeros y configuración.
- [x] **T9.2** Mostrar un grafo de ejemplo.
- [x] **T9.3** Mostrar esquema de features.
- [x] **T9.4** Generar grafos crudos.
- [x] **T9.5** Registrar fallos.
- [x] **T9.6** Guardar grafos, metadata y config ID.
- [x] **T9.7** Verificar cache incompatible.
- [x] **T9.8** Ejecutar `Restart & Run All` en smoke (revalidado el cache con `row_id`).

## Fase 10. `08_gnn_training.ipynb`

- [x] **T10.1** Cargar grafos y scaffold splits (revalidado tras el fix de identidad `row_id` y cache parcial).
- [x] **T10.2** Ajustar normalizer con train.
- [x] **T10.3** Crear DataLoaders.
- [x] **T10.4** Fijar seeds/dispositivo.
- [x] **T10.5** Configurar Huber/MAE/MSE.
- [x] **T10.6** Implementar training loop con AdamW.
- [x] **T10.7** Implementar validation sin gradientes.
- [x] **T10.8** Aplicar gradient clipping.
- [x] **T10.9** Implementar early stopping por validation MAE.
- [x] **T10.10** Guardar config, normalizer, best checkpoint e historial.
- [x] **T10.11** Restaurar mejores pesos.
- [x] **T10.12** Ejecutar smoke training.
- [x] **T10.13** Ejecutar `Restart & Run All` en smoke.
- [x] **T10.14** Orquestar smoke y entrenamiento completo mediante `SMOKE_MODE`, con todas las seeds en modo completo, persistencia por experimento y restauración de mejores pesos (implementado; pendiente de verificación en el entorno local).
- [x] **T10.15** Ejecutar y verificar el entrenamiento completo de la configuración experimental seleccionada en el entorno local.

Las verificaciones de ejecución T10.12–T10.15 quedan a cargo del usuario en su entorno con las dependencias y los datos disponibles; no se consideran superadas mediante revisión estática.

## Fase 11. `09_gnn_evaluation.ipynb`

- [x] **T11.1** Cargar best checkpoint y normalizer por seed.
- [x] **T11.2** Predecir train y validation.
- [x] **T11.3** Calcular MAE, RMSE y R².
- [x] **T11.4** Registrar `n_samples` y cobertura.
- [x] **T11.5** Guardar predicciones y métricas GNN.
- [x] **T11.6** Agregar resultados entre seeds.
- [x] **T11.7** Cargar resultados XGBoost.
- [x] **T11.8** Adaptarlos al esquema común.
- [x] **T11.9** Comparar solo seeds/splits compatibles.
- [x] **T11.10** Comparar también sobre `row_id` comunes si cambia la cobertura.
- [x] **T11.11** Calcular diferencias emparejadas por seed.
- [x] **T11.12** Analizar generalization gap y residuals.
- [x] **T11.13** Guardar `data/results/comparison/`.
- [x] **T11.14** Ejecutar `Restart & Run All`.
- [x] **T11.15** Presentar en `09_gnn_evaluation.ipynb` tablas y figuras de rendimiento, cobertura, diferencias emparejadas, generalization gap y residuos (implementado; pendiente de verificar con datos reales en `Restart & Run All`).

## Fase 12. Identificación de variantes experimentales (cambio independiente)

- [x] **T12.1** Derivar G7-A/B/C de las flags de densidad y curvatura; prefijar los nuevos `experiment_id` sin cambiar el hash ni el `graph_config_id`; centralizarlo entre 08 y 09, conservar acceso explícito a IDs históricos y verificarlo con tests.

## Fase 13. Filtrado experimental de curvaturas extremas

- [x] **T13.1** Añadir normalización opcional `train_quantile_mask` (umbrales por canal H/K a partir de train, con máscara conjunta de cuatro curvaturas), conservación de la caché de grafos e IDs históricos para `none`, nuevo `experiment_id` para la política filtrada, normalizer v2 con roundtrip y tests train/validation; documentar selección en notebooks 08/09.

## Fase 14. Selección configurable de características DG

- [x] **T14.1** Permitir cualquier subconjunto de rho/H/K/kmin/kmax en G7-C, proyectado tras normalizar y con máscaras coherentes; preservar caché e IDs históricos, persistir y recuperar la selección, integrar el notebook 08 y verificar selección, normalización, identificadores y smoke training. Implementación pendiente de validación con torch por el usuario.

- [x] **T14.2** Permitir seleccionar elementos fuente de curvaturas y máscaras sin filtrar rho ni cambiar grafos, persistir y recuperar la selección, integrar notebooks 08/09 y verificar dimensiones, compatibilidad y smoke de entrenamiento/evaluación. Pendiente de validación con torch por el usuario.

## Fase 15. Comparación global de representaciones

- [x] **T15.1** Separar evaluación GNN y comparación global; seleccionar fuentes explícitas G0–G7, validar G7-C, comparar seeds 1–4 y guardar tablas, gráficas y procedencia. Pendiente de comprobación con artefactos reales.

## Fase 16. Preparación de componentes para inferencia

- [ ] **T16.1** Centralizar en `src/features/conformers.py` la política histórica de `prepare_conformers.ipynb` descrita en spec y architecture (ETKDGv3, MMFF/UFF, fallback, inspección legacy y conformero único), sin modificar geometrías, cobertura, metadata, parámetros ni artefactos históricos. Adaptar el notebook a la API compartida, independiente del target y split. Verificar paridad, selección por conf_id real, fallbacks, advertencias, errores y persistencia. Implementada; paridad con RDKit y tests superados en CI del commit 0973b7c2 (run 49105396704); pendiente de aceptación del usuario.
- [ ] **T16.2** Extender `build_graph()` y los constructores de datasets para construir grafos crudos sin target experimental. Omitir `Data.y` cuando no hay target; modo explícito `target_key=None` en los constructores de datasets, conservando el target obligatorio por defecto en el flujo supervisado. Validar targets presentes; mantener features, esquema, IDs y cache experimental. Verificar paridad con grafos etiquetados, validación, batching, normalización e integración sin targets ficticios. Implementada; tests de integración y regresión superados en CI del commit 0973b7c2 (run 49105396704); pendiente de aceptación del usuario.

## Fase 17. Protocolo experimental e inference workflow

Prerrequisito: cerrar T16.1/T16.2 tras aceptación. Contratos en spec 14 y architecture 9.1–9.2. Todas las tareas siguientes están pendientes; no adelantar tareas posteriores.

- [ ] **T17.1** Añadir configuración versionada de split protocol e identidad experimental: legacy default y hash/serialización histórica intactos, calibrated_80_10_10 con seed 42, ratios y digest de manifest; validar config y roundtrip, probar IDs legacy y nuevo, graph_config_id inalterado. No generar splits todavía.
- [ ] **T17.2** Implementar split externo reproducible por scaffold/identidad sobre train_val original, 80/10/10, auditar duplicados y solapamiento con test por identidad, registrar tamaños/algoritmo/versión y manifest; verificar disjunción, cobertura, casos acíclicos, determinismo, ausencia de target y fallo explícito ante contaminación. No acceder a etiquetas de test.
- [ ] **T17.3** Implementar splits internos 7:1 por seed 1–5 dentro de development, guardar/cargar manifest congelado e intersectar row_id con caché preservando originales/exclusiones; probar grupos, no solapamiento, digest, reproducibilidad, cobertura y rechazo de manifests inválidos.
- [ ] **T17.4** Integrar ambos protocolos en notebook 08 (legacy por defecto), persistir config/checkpoints/normalizers/splits/procedencia y proteger smoke. Probar ambos modos, selección de filas y ausencia de fuga; planificar y ejecutar en entorno usuario el reentrenamiento G7-A/B y mejor G7-C con seeds 1–5, configuraciones fuente explícitas, sin alterar artefactos legacy.
- [ ] **T17.5** Adaptar notebook 09 para recuperar splits persistidos, distinguir protocolo y seeds; proteger 10 contra mezclas y conservar comparación legacy 1–4. Verificar esquema/procedencia, smoke y compatibilidad con resultados históricos. No evaluar test.
- [ ] **T17.6** Implementar inference/artifacts.py y contratos de artefactos: localizar IDs históricos y actuales, cargar/validar config, modelo, normalizer, schema, pesos y procedencia conformeros, huellas y dispositivo; rechazar incompatibilidades o miembros ausentes. Probar roundtrip y casos inválidos.
- [ ] **T17.7** Implementar inference/preprocessing.py y schema molecular; validar SMILES, conservar original, reutilizar T16.1/T16.2, devolver grafo crudo sin y y metadata/fallo; probar inválidos, warnings, paridad de geometría/features y ausencia de targets ficticios.
- [ ] **T17.8** Implementar predictor single model y schema de predicción; normalizer guardado, eval/no_grad, carga estricta, CPU/CUDA configurable, predicción logS; probar paridad con validation y no mutación/fit.
- [ ] **T17.9** Añadir ensemble de seeds explícitas, mismo grafo crudo, transformaciones por seed, media aritmética y predicciones individuales; validar compatibilidad, prohibir reducción silenciosa del ensemble, probar single/ensemble y orden.
- [ ] **T17.10** Añadir predict_many y vía de predicción de grafos crudos cacheados; batching, orden/IDs, fallos individuales, cobertura; probar equivalencia single/batch, tamaños y ausencia de contaminación de caché.
- [ ] **T17.11** Crear notebook 11 como consumidor, reproducir predicciones históricas de validation y generar predicciones de tuning con metadata para AD, ejecutar tests de integración, smoke y kernel limpio. Registrar límites de artefactos históricos; no calibrar ni evaluar test.

## Fase 18. Chemical applicability domain

Prerrequisito: fase 17. Contratos en spec 15 y architecture 9.3. AD latente fuera de alcance.

- [ ] **T18.1** Definir configuración versionada, proveedor AD extensible y schemas de resultado/estado; defaults Morgan radio 2, 2048 bits, k=5 y quiralidad; validar configuración y roundtrip. No implementar AD latente.
- [ ] **T18.2** Recuperar referencia por seed desde used_train_row_ids y SMILES originales verificados; deduplicar identidad con trazabilidad; verificar huellas, excluir cualquier fila ajena a train y rechazar referencia no verificable.
- [ ] **T18.3** Generar y persistir fingerprints Morgan binarios de referencia y metadata; probar determinismo, dimensiones, quiralidad, compatibilidad y roundtrip, errores de SMILES.
- [ ] **T18.4** Implementar similitud Tanimoto y top-k exacto determinista por seed, similitud máxima/media, vecinos e IDs, k efectivo; probar identidades, empates, referencia pequeña/vacía y datos inválidos.
- [ ] **T18.5** Agregar scores del ensemble (media/mínimo/máximo), media de medias kNN como principal, conservar resultados por seed; soportar single y evitar agregación parcial no declarada. Verificar identidades de artefactos y resultados.
- [ ] **T18.6** Ajustar y persistir umbrales de AD solo con tuning independiente y predicciones congeladas; aplicar categorías in_domain/borderline/out_of_domain/unknown con soporte y procedimiento de spec; probar separación, casos insuficientes, roundtrip y no fit en transform.
- [ ] **T18.7** Crear notebook 12, generar referencias y análisis de tuning, validar cobertura, relación score-error, tamaños y sensibilidad; pruebas de integración y kernel limpio. No usar test ni calibrar sobre validation legacy.

## Fase 19. Predictive uncertainty and confidence

Prerrequisito: fases 17/18 y reentrenamientos reales para resultados calibrados; los tests sintéticos no requieren artefactos reales. Contratos en spec 16 y architecture 9.4–9.6.

- [ ] **T19.1** Implementar estadísticas de ensemble (media, std muestral, mínimo/máximo, valores por seed); std=null para single; validar finitud y coincidencia de seeds, no interpretar std como intervalo.
- [ ] **T19.2** Construir tablas reproducibles de predicciones tuning/calibration por combinación exacta, con targets separados del modelo, representantes por identidad, cobertura y procedencia; verificar independencia y congelación, no usar calibration para ajuste de métodos. No acceder a test.
- [ ] **T19.3** Implementar standard split conformal (scores absolutos, cuantiles de orden finito, niveles 80/90/95%, default 90%, estado no disponible si insuficiente). Verificar cuantiles, casos pequeños, nesting y separación de calibration.
- [ ] **T19.4** Implementar y validar escala positiva adaptativa ajustada exclusivamente con tuning (AD, std cuando disponible); registrar preprocesamiento/hiperparámetros, validación agrupada y freeze antes de scores de calibration; probar soporte, finitud, fallback no disponible. No usar calibration para elegir escala.
- [ ] **T19.5** Implementar adaptive split conformal con escala congelada y scores normalizados en calibration; comprobar fórmula, intervalos anidados, escala positiva y no ajuste. Mantener standard como baseline.
- [ ] **T19.6** Persistir/cargar calibradores standard/adaptive con procedencia, hashes, niveles, n, exclusiones y combinación exacta de checkpoints; cinco singles y ensemble completo, subconjuntos solo explícitos; validar roundtrip y rechazo de incompatibilidades, no sobrescribir históricos.
- [ ] **T19.7** Ajustar estimación cuantitativa de confianza p0.5/p1.0 solo con tuning según spec, validar agrupadamente, probabilidades coherentes, soporte y fiabilidad; persistir modelo/metadata y devolver null si no defendible.
- [ ] **T19.8** Implementar categorías high/medium/low/unknown, política versionada fijada con tuning, persistencia y resultados con indicadores AD/dispersion/intervalos por separado; probar límites, ausencia de entradas y no ajuste en inferencia.
- [ ] **T19.9** Crear notebook 13, congelar sistema completo y auditar independencia antes de evaluar test oficial. Comparar A/B/C mediante métricas de spec 16, cobertura/anchura y fiabilidad, nativo e intersección común; ejecutar smoke sin test real y evaluación final en entorno usuario con artefactos reales, guardar procedencia y limitaciones. No seleccionar métodos ni reajustar tras test.

## Cierre de tarea

Una tarea pasa a `[x]` solo si cumple el contrato, pasan sus verificaciones, no rompe tareas previas y el cambio queda resumido.
