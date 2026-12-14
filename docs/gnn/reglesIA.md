---
nombre: reglesIA.md
version: "1.3"
descripcion: Reglas de programación agéntica para G7
---

# Reglas de programación agéntica — G7

## 1. Principio

G7 se implementa desde cero mediante desarrollo guiado por especificaciones.

Antes de cada tarea el agente debe consultar:

1. `spec.md`;
2. `architecture.md`;
3. `tasks.md`;
4. `reglesIA.md`.

Jerarquía:

- `spec.md`: comportamiento;
- `architecture.md`: interfaces y dependencias;
- `tasks.md`: alcance de la tarea;
- `reglesIA.md`: proceso de trabajo.

Si los documentos se contradicen, el agente debe señalarlo antes de implementar.

## 2. Ciclo por tarea

Para cada `Tn.m`:

1. leer el contrato;
2. inspeccionar solo dependencias relevantes;
3. declarar alcance;
4. identificar entradas, salidas y casos límite;
5. implementar únicamente esa tarea;
6. ejecutar tests/smoke checks;
7. comparar con el contrato;
8. resumir archivos modificados y decisiones;
9. cerrar la tarea antes de iniciar otra.

No ampliar el alcance para refactorizar código no relacionado.

## 3. Límites

Los agentes no deben:

- modificar G0–G6 sin necesidad documentada;
- cambiar scaffold splits históricos; el nuevo protocolo calibrado solo se implementa en T17.1–T17.5 conforme a spec 14;
- cambiar política de H sin actualizar documentación y cache;
- introducir descriptores globales como node features;
- implementar el Transformer futuro;
- introducir multi-conformer, equivariance o pretraining sin nueva especificación;
- añadir dependencias sin justificarlo;
- eliminar moléculas problemáticas silenciosamente;
- ocultar NaN/Inf;
- sustituir curvaturas inválidas por cero sin su máscara;
- usar test para seleccionar hiperparámetros.

## 4. Datos y leakage

Solo train puede utilizarse para:

- ajustar normalización;
- optimizar pesos;
- estimar estadísticas aprendidas del preprocessing.

Validation puede utilizarse para:

- early stopping;
- selección de checkpoint;
- comparación de configuraciones.

Test queda reservado para evaluación final. En el nuevo protocolo, development contiene train/validation por seed, tuning y calibration son comunes e independientes del ajuste de pesos y normalizers. Tuning ajusta AD, escala adaptativa y confianza; calibration solo cuantiles de métodos congelados. No reutilizar validation legacy como calibración independiente.

El target no participa en la construcción de `x`, `edge_attr`, `pos` ni del normalizer.

Los grafos cacheados deben ser crudos y reutilizables independientemente del split.

## 5. Corrección química y geométrica

Verificar:

- índice RDKit = índice de nodo;
- alineación entre `z`, `x_chem`, `x_dg` y `pos`;
- política de H uniforme;
- identidad atómica real conservada en `z`;
- `Other` solo para canales de densidad;
- `is_bonded` diferencia enlace de proximidad espacial;
- distancias finitas;
- aristas coherentes;
- curvaturas inválidas con máscara;
- ningún NaN/Inf llega al modelo.

### Preparación y persistencia de conformers

El notebook vigente es `prepare_conformers.ipynb`. Preservar la política histórica de spec `2:

- ETKDGv3: cinco conformeros solicitados (el pruning puede reducir el número efectivo), seed fija 42 por molécula en AqSolDB, RMS pruning 0.5 Å, un hilo de embedding e hidrógenos explícitos mediante `Chem.AddHs`.
- Optimización de hasta 200 iteraciones, `numThreads=0` (todos los hilos disponibles).
- MMFF si dispone de parámetros para toda la molécula; UFF solo si MMFF no dispone de parámetros y UFF sí.
- Seleccionar el resultado convergido (status 0) de menor energía finita, conservando la correspondencia `conf_ids[i] ↔ optimization_results[i]` y devolviendo el `conf_id` real de RDKit.
- Si el campo de fuerza aplicable no produce resultados convergidos de energía finita, o no hay parámetros de ninguno de los campos, seleccionar `conf_ids[0]`. No intentar UFF tras falta de convergencia de MMFF. Registrar `ETKDG_fallback`, campo de fuerza intentado, `force_field=null`, `energy=null` y motivo del fallback. Como la optimización histórica actúa in situ, este fallback no garantiza coordenadas ETKDG originales sin optimizar; no restaurarlas ni afirmar convergencia.
- Política geométrica `legacy`: excluir coordenadas ausentes, vacías, mal dimensionadas o no finitas y distancias no finitas. Conservar con advertencia `single_atom` los monoátomos y con `close_atom_pair` los pares a menos de 0.05 Å; permitir geometrías planares. No corregir geometrías artificialmente ni eliminar fragmentos. Las distancias entre fragmentos desconectados pueden ser artificiales.
- Conservar exactamente un conformero, su `conf_id` real, el método, energía, fallback y advertencias. Registrar las excepciones de generación/optimización/validación y las exclusiones con etapa y motivo. No añadir, eliminar ni reordenar átomos después de fijar la geometría.

Conservar los registros y splits oficiales, `input_row_index` y metadata; no seleccionar conformeros mediante el target. No sustituir la inspección legacy por `validate_conformer_geometry` estricta. T16.1 ha centralizado esta política en `src/features/conformers.py`, sin alterar resultados ni cobertura. No duplicar la lógica química en futuros notebooks de inferencia.

## 6. Modelo

La GNN debe realizar message passing real.

No es válido:

- MLP sobre vector molecular agregado;
- ignorar `edge_index`;
- recibir `edge_attr` pero no usarlo;
- hacer pooling antes del message passing.
- concatenar `data.pos` con `data.x` en la arquitectura GINE;

El encoder debe:

- usar embedding de `z`;
- incorporar `x`;
- propagar por `edge_index`;
- usar `edge_attr`;
- obtener embeddings atómicos;
- aplicar pooling;
- exponer `encode()`.
- la geometría 3D debe entrar mediante atributos invariantes derivados.

Cualquier cambio de GINE requiere actualizar antes la arquitectura.

## 7. Notebook de preparación de conformers

`prepare_conformers.ipynb`:

- carga las particiones oficiales de AqSolDB;
- genera conformers 3D;
- optimiza las geometrías;
- selecciona el conformero convergido de menor energía finita o aplica el fallback explícito de la política histórica;
- comprueba la integridad geométrica y registra advertencias legacy no excluyentes;
- registra moléculas excluidas;
- guarda el artefacto de conformers y su manifest.

No:

- construye grafos;
- calcula features GNN;
- normaliza datos;
- entrena modelos;
- modifica los targets;
- modifica los splits.

La generación debe ser reproducible a partir de los parámetros y semillas registrados.

El artefacto se guarda en:

`data/conformers/aqsoldb/conformers.pkl`

Los artefactos generados dentro de `data/` no deben incorporarse al repositorio Git.

## 8. Notebook 07 — grafos

`07_gnn_graph_generation.ipynb`:

- carga los datos oficiales de AqSolDB;
- carga el artefacto persistido de conformers;
- valida la correspondencia entre moléculas y conformers;
- construye grafos;
- valida shapes y esquemas;
- registra fallos;
- guarda grafos crudos.

No:

- genera conformers;
- modifica geometrías;
- cambia la política de hidrógenos;
- normaliza;
- entrena;
- calcula comparaciones finales.

Si el artefacto de conformers no existe o es incompatible, debe detenerse explícitamente.

### Grafos sin target (T16.2, implementada y aceptada por el usuario)

No inventar targets para inferencia (ni cero ni NaN). El grafo sin target no contiene `Data.y`. Los constructores de datasets exigen target por defecto y solo admiten su ausencia en modo explícito `target_key=None`. Validar targets presentes y preservar features, IDs, cache supervisado y comportamiento previo. No mezclar grafos sin target con el cache experimental de AqSolDB.

## 9. Notebook 08 — entrenamiento

`08_gnn_training.ipynb` debe:

- utilizar las seeds oficiales 1–5, con scaffold split y normalizador propios por seed; preservar legacy y añadir calibrated_80_10_10 solo en fase 17;
- ajustar normalizer solo con train;
- crear DataLoaders;
- usar correctamente `train()`/`eval()`;
- desactivar gradientes en validation;
- usar AdamW;
- aplicar clipping si está configurado;
- hacer early stopping por validation MAE;
- restaurar los mejores pesos;
- guardar config, normalizer, checkpoint e historial;
- detenerse de forma explícita ante NaN/Inf en loss o gradientes.

Huber puede ser la loss inicial; MAE sigue siendo la métrica primaria.

## 10. Notebook 09 — evaluación

`09_gnn_evaluation.ipynb`:

- no entrena;
- no reajusta normalizers;
- recalcula predicciones con best checkpoints;
- evalúa train y validation;
- calcula MAE, RMSE y R²;
- conserva IDs/SMILES;
- conserva análisis individuales del modelo.

`10_representation_comparison.ipynb` compara resultados persistidos de G0–G7.

Toda tabla comparativa debe incluir como mínimo:

- modelo;
- representación;
- seed;
- split;
- `n_samples`;
- cobertura;
- MAE;
- RMSE;
- R².

## 11. Comparación GNN vs ML clásico

Para comparar con XGBoost:

- usar mismos seeds y scaffold splits;
- verificar `row_id`;
- usar las mismas métricas;
- informar cobertura;
- si cambia la cobertura, comparar además la intersección común;
- usar diferencias emparejadas por seed en comparaciones principales;
- usar train para diagnosticar ajuste y validation para generalización.

No se debe concluir superioridad a partir de splits distintos o poblaciones distintas.

## 12. Pruebas mínimas

### Configuración
- defaults válidos;
- errores en valores inválidos;
- serialización.

### Node features
- shape;
- orden;
- finitud;
- aromaticidad;
- quiralidad;
- H;
- elementos raros.

### Edges
- covalent/radius/hybrid;
- bidireccionalidad;
- no duplicados;
- cutoff;
- atributos;
- RBF/kernel.

### DG
- canales ausentes;
- `Other`;
- máscaras;
- singularidades;
- no NaN/Inf.

### Grafo
- shapes;
- dtypes;
- metadata;
- batching.

### Normalizer
- fit solo train;
- máscaras;
- columnas no escaladas;
- guardado/carga.

### Modelo
- forward;
- backward;
- batch variable;
- uso de `edge_attr`.

### Integración
- traslación;
- rotación;
- permutación;
- checkpoint roundtrip;
- notebooks en kernel limpio.

## 13. Git

- una tarea por cambio pequeño y revisable;
- commits con ID de tarea;
- no hacer merge a `main` sin aprobación;
- no mezclar tareas sin necesidad;
- mantener 07 = grafos, 08 = training, 09 = evaluación, 10 = comparación global legacy; 11 = inference, 12 = AD, 13 = UQ/confianza en fases 17–19.

## 14. Cambios de diseño

Si aparece una decisión no contemplada:

1. actualizar `spec.md` o `architecture.md`;
2. actualizar `tasks.md`;
3. después modificar código.

La implementación no debe convertirse en la fuente de requisitos.

## 15. Tarea terminada

Una tarea solo se considera terminada si:

- cumple el contrato;
- pasan las verificaciones;
- no rompe tareas previas;
- no introduce leakage;
- el agente puede explicar el cambio;
- documentación y código siguen alineados.

Una mejora de métrica no compensa una implementación metodológicamente incorrecta.

## 16. Reglas de las fases 17–19 (diseño aprobado, implementación pendiente)

- Preservar `legacy` como default, incluidos splits, hashes y artefactos. El protocolo nuevo es 80/10/10 sobre train_val original, seed 42, agrupación por scaffold/identidad, seeds internas 1–5. Fijar manifest antes de entrenar; no reasignar exclusiones. No mezclar protocolos en 10. Registrar discrepancias de tamaños y auditoría de solapamiento/uso previo de test; bloquear evaluación independiente si no verificable.
- No usar etiquetas para asignar splits ni targets de test en ajuste. Train solo para pesos/normalizer/referencias AD; validation para checkpoint/configuración; tuning solo para umbrales AD, escala y confianza; calibration exclusivamente para cuantiles de predictor y score congelados; test solo evaluación final. No calibrar ensemble con validaciones solapadas.
- No usar defaults actuales para reconstruir artefactos históricos ambiguos. Verificar huellas, esquemas, geometría y normalizers por seed. No cargar artefactos no confiables, hacer fit, modificar pesos, inventar y ni descartar miembros de ensemble. Conservar orden de batch, errores individuales y cobertura.
- AD únicamente con used_train_row_ids de cada modelo; deduplicar con procedencia y usar el mismo contrato de identidad/fingerprint. No usar datos de otras particiones como referencia. Categorías ajustadas con tuning, unknown si insuficiente; AD latente fuera de alcance.
- Conformal: cuantil corregido ceil((n+1)*(1-alpha)), no interpolar ni truncar para fabricar intervalo finito, no usar calibration para seleccionar método o escala. Registrar n efectivo, duplicados, supuestos y cobertura empírica; no presentar cobertura marginal como garantía individual/OOD. Calibrador de combinación exacta de seeds/checkpoints/normalizers/splits; sin coincidencia, no disponible.
- Confianza solo con tuning, probabilidades coherentes y soporte verificable; no convertir AD/std en porcentaje arbitrario. No usar resultados de test para ajustar umbrales, escoger método o recalibrar. Reportar unknown y limitaciones, no ocultar fallos.
- Mantener módulos reutilizables; notebooks solo consumidores. No implementar fase 20, AD latente, nueva política de conformeros ni nueva arquitectura GNN durante estas fases.
- Tests con datos sintéticos y CI no sustituyen verificaciones con datos/artefactos reales cuando el contrato las exige. No marcar tareas como completadas sin aceptación, evidencia de ejecución y resumen de limitaciones. Los cambios de diseño deben actualizar primero spec/architecture y tasks, sin alterar alcance posterior por conveniencia.
