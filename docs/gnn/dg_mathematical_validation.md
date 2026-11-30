# Fase 1 — Validación matemática de densidad y curvatura DG

## Alcance

Se valida la implementación existente en `src/features/dg_gl_features.py`,
`src/features/curvature_features.py` y la delegación de derivadas realizada por
`src/gnn/density_features.py`. No se modifica la formulación DG ni las
configuraciones experimentales de G7-A/B/C.

Las pruebas de regresión independientes están en
`tests/gnn/test_dg_mathematical_validation.py`.

## Métodos de contraste

| Funcionalidad | Referencia independiente |
| --- | --- |
| Kernels `exponential` y `lorentz` | Expresiones escalares y diferencias finitas centradas de primer y segundo orden |
| Campo de densidad | Suma escalar de contribuciones elegibles y pesos fuente |
| Gradiente y Hessiano | Diferencias finitas centradas de la función escalar de densidad, conservando fija la máscara de pares |
| Curvatura media y gaussiana | Superficies implícitas de esfera, plano, cilindro y silla con curvaturas conocidas |
| Curvaturas principales | Relaciones `kappa_min + kappa_max = 2*H` y `kappa_min*kappa_max = K` |
| Mascaramiento | Gradiente nulo, umbrales absoluto/relativo, discriminante no físico, ausencia de fuentes |
| Invariancias | Traslación, rotación (covarianza de gradiente/Hessiano) y permutación coherente de fuentes |
| Exclusión vdW | Puntos por debajo, exactamente en, y por encima del umbral `d = R_i + R_j` |
| Precisión `float32` | Subdesbordamiento del kernel `exponential` con `(order, tau) = (3.5, 0.3)` |

## Interpretación matemática

La densidad se define como una suma de kernels radiales ponderados sobre
pares elegibles. La diferenciación se aplica **con la máscara de pares fija**.
Al cruzar `d = R_i + R_j`, la máscara dura cambia de estado y el campo
resultante es discontinuo. Por tanto, las derivadas analíticas del código
representan las derivadas en regiones de elegibilidad constante, **no**
derivadas globales a través del límite de exclusión. Las diferencias finitas
tampoco deben cruzar ese límite.

Para una fuente con un campo radial decreciente, las isosuperficies son
esferas: la curvatura media tiene magnitud `1/r` y la gaussiana `1/r²`.
La convención de signo de `H` depende de la orientación de la normal
implícita; los tests comprueban la convención implementada.

La curvatura puede ser invariante a una multiplicación positiva del campo
por un factor constante, **pero la máscara absoluta del gradiente no lo es**.
Esto explica por qué un kernel con amplitud pequeña puede dar valores
matemáticamente significativos antes del filtrado y, sin embargo, quedar
invalidado por un umbral de gradiente absoluto.

En `(3.5, 0.3)`, el campo puede subdesbordar en `float32` incluso para
pares inmediatamente elegibles. El test documenta esta limitación sin
atribuirle automáticamente una pérdida específica de MAE.

## Verificación

Ejecutar desde la raíz del repositorio:

```bash
python -m unittest tests.gnn.test_dg_mathematical_validation -v
python -m unittest discover -s tests/gnn -p "test_*.py" -v
```

La CI `.github/workflows/gnn-config-tests.yml` incluye la rama
`gnn-checks`.

## Límites de la validación

- Los tests numéricos son controles deterministas sobre geometrías
  sintéticas. No sustituyen la auditoría estadística de los grafos de AqSolDB.
- No se ha demostrado estabilidad de las curvaturas ante perturbaciones
  geométricas arbitrariamente pequeñas, ni que el criterio de regularidad
  existente sea óptimo. Estas cuestiones pertenecen a la fase 4.
- No se ha decidido cambiar el cutoff geométrico o el umbral del gradiente:
  primero deben justificarse científicamente y mediante ablaciones.
- Una prueba que pasa dentro de una tolerancia numérica no demuestra
  exactitud universal para todos los órdenes, escalas o moléculas.

## Resultado de la fase

Las pruebas de regresión delimitan las fórmulas que se consideran verificadas
en los casos ensayados y documentan explícitamente sus límites. Los siguientes
pasos son la auditoría cuantitativa de densidades G7-B (fase 2) y, más
adelante, el estudio de estabilidad de curvaturas (fase 4).
