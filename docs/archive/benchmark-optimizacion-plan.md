# Optimización de las baterías de benchmarks

Acordado el 29/11. Correrlo todo cuesta ~42 min/modelo (Fulcrum ~16,7 min,
BFCL ~10,1 min, IFEval ~8 min, más Corrala y Escriba), y queremos **añadir**
capacidades y documentos largos sin que el tiempo total se dispare. Estas
pruebas son además el **paso previo a fine-tuning/QLoRA**: por eso ya se guarda
comprimido cada intercambio del runner y los ficheros de cada intento
(`benchmark_captures`/`benchmark_artifacts`, v0.147.0), que son la materia prima
de los datasets.

Contexto que no hay que repetir: el contrato de diagnóstico por caso
(`runs.jsonl`, `ocabra_replay.py`) está en `docs/tasks/benchmark-diagnosis-encargos.md`;
cómo se ejecutan y puntúan las baterías, en `docs/BENCHMARKS.md`.

## Estado

| # | Item | Estado |
|---|------|--------|
| 1 | Velocidad en su propia batería + prueba rápida | Implementado en 0.148.0 |
| 2 | Paralelismo en BFCL e IFEval | Implementado en 0.148.0 |
| 3 | Reutilizar resultados con el mismo snapshot | **Descartado** |
| 4 | Criba + ronda final (nuevas categorías BFCL) | Implementado en 0.148.0 |
| 5 | Vista de capacidades + suite de documentos largos | Implementado en 0.148.0 |
| 6 | Mapa complementario de seis habilidades + cobertura global | Implementado en 0.156.0 |
| 7 | Velocidad de embeddings comparable por CPU/GPU y host | Implementado en 0.159.0 |

API de proveedores externos implementada para todas las suites de chat de estas baterías.

## 1 — Velocidad en su propia batería, con una prueba rápida

Hoy el rendimiento (t/s de prefill y de generación, TTFT) se mezcla con la
calidad dentro de cada batería. Sacarlo a una **batería de velocidad propia**
que cargue el modelo una sola vez y mida:

- prefill (t/s) a varios tamaños de prompt representativos,
- generación (t/s) y TTFT,
- sin puntuar calidad: es un número de rendimiento del despliegue, no del modelo.

Y una **prueba rápida** (un solo caso corto) para validar que un modelo
responde y a qué velocidad, antes de lanzar la batería larga. Sirve de smoke y
de criba de entrada (ver item 4).

## 2 — Paralelismo en BFCL e IFEval

BFCL (400 casos) e IFEval corren **secuencialmente**. El servidor ya admite
concurrencia (FairSlotGate, caps por tamaño de prefill), así que lanzar los
casos en paralelo —con un límite acorde a los slots del modelo medido— recorta
mucho los ~10 + 8 min sin cambiar el resultado, porque cada caso es
independiente. Respetar:

- el muestreo del fabricante / servidor (no tocar lo que ya hace la suite),
- un límite de concurrencia configurable, para no contaminar la medición de
  velocidad (que debe correr en serie, item 1),
- orden estable en `runs.jsonl` para el diagnóstico y el replay.

## 3 — Reutilizar resultados con el mismo snapshot — DESCARTADO

Se valoró cachear resultados cuando el modelo y su configuración no cambian
entre ejecuciones. **No se hace**: el valor de volver a medir (detectar
regresiones del despliegue, no solo del modelo) pesa más que el tiempo ahorrado,
y complica la invalidación. Documentado como decisión para no reabrirlo.

## 4 — Criba + ronda final

Dos presets independientes en el lanzador:

1. **Criba · corta** incluye la prueba rápida y un subconjunto de cada batería.
2. **Final · larga** incluye las suites completas y las categorías de BFCL core
   (múltiples, paralelas e irrelevancia). Quien lanza la prueba elige los modelos
   directamente o después de comparar sus resultados cortos.

Encaja con el ranking por cohorte homogénea de `docs/BENCHMARKS.md` (preferir
`core` sobre `simple_python`, `full` sobre `quick`).

## 5 — Vista de capacidades + documentos largos

**Capacidades** que el cliente entiende, por encima de la métrica cruda de cada
batería. Mapa inicial de batería/métrica → capacidad:

- **Manejar textos** — Escriba (cobertura/precisión).
- **Copiar información fielmente** — exactitud en extracción (candidata: aguja
  en el pajar / needle-in-haystack, ver abajo).
- **Seguir instrucciones precisas** — IFEval.
- **Orquestar procesos complejos** — Fulcrum (`capability_rate`).
- **Usar herramientas** — BFCL.

Cada capacidad agrega una o varias métricas normalizadas; la vista las muestra
por modelo para comparar perfiles, no solo un número global.

**Documentos largos**: suite nueva que estresa contexto largo. Incluye
**needle-in-haystack** (insertar un dato en un texto largo y pedir recuperarlo a
distintas profundidades y longitudes) como prueba de «copiar información» y de
que el contexto efectivo del despliegue aguanta. Mide recuperación, no estilo.

## Relación con fine-tuning

Todo lo que capturan las baterías (intercambios + ficheros por intento) es el
material para construir datasets de QLoRA: casos donde un modelo base falla y
otro acierta, con el prompt, las tools y la respuesta exactas. La criba (item 4)
además etiqueta qué modelos/casos merecen entrar en ese material.

## 6 — Mapa complementario y cobertura global

La suite propia `capacidades` cubre los huecos que no representaban las
baterías externas: salida estructurada, cálculo y unidades, razonamiento sobre
contexto largo con versiones y contradicciones, estado en conversación,
seguridad agéntica frente a instrucciones no confiables y robustez en español.
Usa tres casos deterministas por habilidad; `criba_capacidades` usa uno.

El agregado `overall_accuracy` entra como sexta dimensión del ranking, pero la
UI conserva las seis tasas individuales. La cobertura es `dimensiones
medidas / 6`: no se redistribuye el peso de una prueba ausente ni se convierte
un dato sin medir en un cero observado.

## Estado tras 0.156.0

Entregado:

- presets Rápido, Completo y Rendimiento separados;
- ejecución equivalente en hub, nodo, pod y proveedor API;
- velocidad por hardware, backend y host, incluido paralelismo ×1–×4;
- documentos largos, fidelidad a fuentes y abstención;
- mapa complementario de seis habilidades y sexta dimensión en el ranking;
- resultados, consumo, tokens, tiempos, capturas y artefactos visibles por ejecución.
- suite dedicada de embeddings con lotes 1/8/32, concurrencia ×1–×4 y vista
  separada por host, CPU/GPU y backend.

Pendiente de calibración con ejecuciones reales:

1. Ejecutar Rápido y Completo sobre una cohorte común de modelos y revisar
   dificultad, ambigüedad, duración y dispersión de los 18 casos nuevos.
2. Decidir si documentos, fidelidad y abstención deben aportar peso directo al
   ranking global o quedar como capacidades diagnósticas, evitando contarlas
   dos veces dentro de Mapa y Escriba.
3. Ampliar seguridad con tools reales, conversación con turnos generados en
   vivo y contexto multi-documento de mayor tamaño después de medir el coste.
4. Mantener mapas separados para modalidades no comparables con chat:
   código/depuración, visión, STT/diarización y embeddings/reranking.

La implementación está completa; estos puntos son la siguiente iteración del
dataset y de su interpretación, no bloqueos del runner ni de la interfaz.
