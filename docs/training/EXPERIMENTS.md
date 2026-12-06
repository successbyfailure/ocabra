# Entrenamientos: experimentos, medidas y lecciones

Registro de lo que se ha entrenado con la página **Entrenamiento**, qué salió, lo
que costó y lo que se aprendió. Complementa a `docs/tasks/training-plan.md`
(arquitectura) y `DATASETS.md` (fuentes). Fechas de 2026.

## Resumen

- El circuito funciona de punta a punta: dataset por receta → validación en el
  hub → entrenamiento en pod (o GPU local) con checkpoints en el hub → GGUF LoRA
  → perfil `llama_cpp.lora` → Final de Benchmarks en un pod con el mismo
  hardware que la base.
- **Ningún LoRA de gemma4:12b está listo todavía.** El v1 funciona bien **sin
  razonamiento** y se rompe con él; el v2 no razona nunca, sobre-rechaza y a
  veces el parser de llama.cpp rechaza su salida. Ver «Lecciones».
- En marcha (05/12): Final sin razonamiento de la base y del v1 en el mismo pod
  (batería 9b7b97a6) y preparación del v3 (ver «v3»).

## Experimentos

| Fecha | Trabajo | Modelo / datos | Dónde | Config | Resultado | Coste |
|---|---|---|---|---|---|---|
| 27/11 | smoke E2B | gemma-4 E2B, canario 203 ej. | 3090 local (Studio) | QLoRA r16, 150 pasos | canario 0/19 → 13/19 servido | — |
| 03/12 | smoke 26B | gemma-4 26B-A4B MoE, canario | A40 pod | QLoRA r16, 150 pasos | 0/19 → 18/19, pico 18,7 GiB; el LoRA de expertos **no convierte a GGUF** | ~0,7 $ |
| 03/12 | 08ce0b20 | E2B, tool-calling-v1 (44,6k) | 3090 pod | QLoRA, 30 pasos | circuito pod completo; GGUF falló (base bnb-4bit, arreglado) | ~0,15 $ |
| 03/12 | 33440df1 | 12b, v1-15k | A40 pod | — | falló al cargar: Unsloth 2026.11.11 no conocía gemma-4-12b-it | ~0,1 $ |
| 03/12 | 8e3b214a / 4520de4b | 12b, v1-15k (sin razonamiento) | A40 pod | QLoRA r16, batch 2×4 y luego 8×1 | 44 s/paso en ambos (A40 limitada por cómputo); cancelado en el paso 1200/1794, eval_loss 0,879 → 0,771 | ~7,7 $ |
| 03/12 | Final 7041174f | LoRA v1 paso 1200 | 3090 pod | — | `capacidades` 0,926 → 0,389: bucles `<|channel>thought` (ver lección 1) | ~1 $ |
| 04/12 | 10f1ed61 | E2B, v1-15k | 3090 pod | QLoRA, imagen core-926 | **loss 0 / NaN** (sin explicar; E2B ya no sirve de banco de pruebas) | ~0,2 $ |
| 04/12 | f56cb484 → 7e8fd33b | 12b, **v2-15k** (18,4 % con razonamiento) | H100 NVL pod | QLoRA+GC batch 8 hasta el paso 200; **bf16 sin GC, batch auto (1×8)** desde el 200 | 16 → **3,1 s/paso**; eval_loss 0,748 → 0,662 (paso 1200) | ~4 $ |
| 04/12 | Final 5d9fd72c | LoRA v2 | 3090 pod | — | cancelada: 500 del parser de llama.cpp y sobre-rechazo (lección 3 y 4) | ~0,5 $ |
| 05/12 | Final 9b7b97a6 | base y LoRA v1 **sin razonamiento** (perfiles `gemma4-12b-nothink`, `gemma4-12b-tools-1200-nothink`) | pod (3090/A6000/4090/5090) | `reasoning_effort: off` en el perfil | cancelada: el perfil base daba 404 en el pod (solo se copiaban los de LoRA) y Corrala encendía el razonamiento del v1 (una petición de 22.955 tokens) | ~0,3 $ |
| 05/12 | Final 1d2f4e10 | lo mismo, con `enforce: ["reasoning_effort"]` (0.178.0) | pod 3090 | razonamiento apagado aunque el cliente lo pida | ver «Resultado sin razonamiento» | ~0,85 $ |
| 05/12 | 680dda39 | 12b, v3-15k | H100 NVL pod | — | cancelado: 1 h 50 min mudo tras el tamaño de batch (tokenizar con varios procesos tras usar CUDA); arreglado en 0.178.2 | ~4,8 $ |
| 05/12 | ded91bf0 | 12b, **v3-15k** (73,8 % con razonamiento, 24 % no llamar) | H100 NVL **SECURE** (la comunitaria no tenía H100/H200/A100) | bf16 sin GC, batch 1×8, LR 1e-4, 1200 pasos, historial «pensando» enmascarado | 4,7 s/paso (13,6k tokens/paso); eval_loss 0,681 → **0,579**; prueba tras entrenar **8/8 en los dos modos**; servido sin 500 | 6,10 $ |
| 06/12 | fb19f768 | 12b, **v4-agent** (14.950: +3.500 conversaciones de agente de Nemotron-Agentic-v2, 11,7 % no llamar, 80 % razonamiento) | H100 NVL SECURE | bf16 + GC, 8192 tokens, **batch auto = 8** | **21,8 s/paso** (850 tok/s): el relleno de un batch de 8 con longitudes de 400 a 8.000 tokens procesaba ~64k tokens para entrenar 18,5k; cancelado | ~1,3 $ |
| 06/12 | 395e4b16 | 12b, v4-agent | H100 NVL SECURE | igual pero **batch 1 × acumulación 8**, LR 5e-5, 800 pasos | 9,2 s/paso (~2.000 tok/s); eval_loss 0,595 → **0,538**; prueba 8/8; servido sin 500 y sin rechazar el cálculo | 5,35 $ |
| 06/12 | Final 56039078 | LoRA v4 | pod RTX 5090 (0,69 $/h; la batería acepta 3090/A6000/4090/5090) | — | ver «Resultado del v4» | ~2,7 $ |
| 06/12 | distill-1/2 | autodestilación para el v5: 8.000 prompts del v4 | 2 nodos 3090 (0,22 $/h) | gemma4:12b, 8 en paralelo, 192k de contexto | 7.494 aceptados: la base acierta sola el ~92 %; 587 correcciones (331 razonamiento guiado, 248 referencia sin razonar); ~6 % descartados (la traza mencionaba la nota o ni con ella acertaba) | ~1,3 $ |
| 06/12 | 080ddc0b | 12b, **v5-selfdistill** (2.825: las 587 correcciones + 3 aciertos de la base por corrección, 500 de agent) | H100 NVL SECURE | bf16 + GC, 8192, batch 1×8, LR 1e-4, 1 época (354 pasos, 4,8 s/paso) | eval_loss 0,295; prueba 8/8; razonamiento corto (160–840) | 2,08 $ |
| 06/12 | Final 56250326 | LoRA v5 | pod 3090 (0,22 $/h) | — | ver «Resultado del v5» | ~1,5 $ |
| 06/12 | c5c79de9 | 12b, **v6** = v5 + bloque de pensamiento vacío tras cada resultado de herramienta (0.181.4) | H100 NVL COMMUNITY (2,59 $/h) | igual que el v5 | eval_loss 0,298; prueba 7/8 (un caso sin razonar, puntual); servido: tras herramienta razona 1/3 (base 0/3, v5 3/3) | 1,68 $ |
| 06/12 | Final edd8a828 | LoRA v6 | pod 3090 | — | ver «Resultado del v6» (tres reinicios del api por despliegues de otra sesión; las suites se reanudaron) | ~1,5 $ |
| 05/12 | Final 91ddcb06 | base gemma4:12b y v3 (con razonamiento por defecto) | pod 3090, llamacpp_mks e9632e1 | — | ver «Resultado del v3»: BFCL +3,6 pero Fulcrum 5/5 → 0/5 completas y fuentes −44 | ~2 $ |

## Medidas útiles

**Velocidad (gemma4:12b, 4096 tokens, batch efectivo 8):**

| GPU | Config | s/paso | tokens/s |
|---|---|---|---|
| A40 48 GB | QLoRA + gradient checkpointing, batch 2×4 u 8×1 | ~44 | ~220 |
| H100 NVL 93 GB | QLoRA + GC, batch 8×1 | ~16 | — |
| H100 NVL 93 GB | **bf16, sin GC**, batch 1×8 | **3,1** | 3.350 |

- En la A40, subir el batch no acelera: está limitada por cómputo y el relleno
  (padding) de los lotes grandes se come la ganancia.
- En la H100, lo que acelera es **no cuantizar y no recalcular activaciones**
  (×5), no el batch.

**Memoria (gemma4:12b):**

- QLoRA + GC: ~7,6 GiB fijos + ~0,37 GiB por cada 1000 tokens del batch por GPU
  (batch 2 → 10,6 GiB; batch 8 → 19,7 GiB).
- bf16 sin GC: batch 1 con 4096 tokens → 55 GiB; batch 2 → 87 GiB (no cabe con
  margen en 93 GB). Sin GC la memoria de activaciones domina.
- Estos números calibran la estimación del diálogo de lanzar.

**Tiempos de CPU (dataset de 44,6k, en el hub con 9 CPU):** plantilla + filtro
156 s, tokenizar 70 s, máscaras 3 s. La validación en el hub (188 s) deja los
textos preparados y el pod no repite esa parte.

**Coste total de la investigación hasta ahora:** ~15 $ en pods.

## Lecciones

1. **El modo de razonamiento hay que entrenarlo explícitamente.** Llama.cpp sirve
   Gemma 4 con razonamiento **activado** por defecto. El v1 se entrenó solo con
   ejemplos sin razonamiento y, servido con razonamiento, entraba en bucle
   (`<|channel>thought<|channel>thought…`) y soltaba basura; con
   `chat_template_kwargs.enable_thinking=false` funcionaba perfecto (JSON exacto,
   cálculo correcto, llamadas en paralelo, no llamar cuando no toca).
   - No era el bloque de pensamiento vacío ni el GGUF de Ollama: se probó a mano
     en la 3060 con la base de Ollama y con el GGUF oficial de Unsloth, igual.
   - La guía de Unsloth para Gemma 4 recomienda **≥ 75 % de ejemplos con
     razonamiento** para conservarlo, o no incluir razonamiento y servir sin él
     («para la mayoría de asistentes, entrenar solo la respuesta final»). El v2
     tenía un 18,4 % y el modo «pensando» quedó vacío (escribe siempre el bloque
     vacío y responde). En la literatura se llama *reasoning-trace collapse*.
2. **Masking con Gemma 4 en Unsloth:** para los modelos que llevan bloque vacío,
   Unsloth detecta `response_part = '<|turn>model\n<|channel>thought\n<channel|>'`,
   así que los ejemplos con razonamiento (que no llevan ese bloque) quedarían sin
   entrenar. Desde la 0.175.6 se pasan las partes explícitas (`<|turn>user\n`,
   `<|turn>model\n`, como en la receta oficial) y se enmascara solo el bloque
   vacío exacto. Verificado decodificando lo que se entrena (CPU, tokenizador
   real).
3. **Parser de llama.cpp («peg-gemma4»):** el v2 en modo «pensando» provoca 500
   «The model produced output that does not match the expected peg-gemma4 format»
   (3 de 6 con temperatura 1). Su salida cruda es `<|channel>thought\n<channel|>`
   seguida de la respuesta sin salto de línea. No hay un issue público con ese
   error exacto; un arreglo en otro proyecto (kekzl/imp #39) trata justo ese
   caso. Probar con un llama.cpp más nuevo que efbf556.
4. **Sobre-rechazo:** con un 42 % de «no llamar / no puedo» el v2 responde a
   veces «I'm unable to provide the JSON…» a peticiones normales. Para la
   irrelevancia, When2Call obtiene más con preferencias (RPO, `train_pref`) que
   con SFT; un dataset cargado de rechazos empuja de más.
5. **Probar el perfil servido antes de una Final**, en los dos modos y como lo
   llama el benchmark (temperatura y muestreo del perfil): las dos Finals
   fallidas se habrían evitado. Script: `~/ocabra-train-analysis/loratest/`
   (en el hub; pendiente integrarlo como paso automático tras entrenar).
6. **Imagen de Unsloth:** `v0.1.924-beta` no conocía gemma-4-12b-it; se usa
   `core-v0.1.926-beta` (Unsloth 2026.11.13, TRL 1.19, sin Studio). Cambios de
   API que rompieron cosas: `warmup_ratio` desapareció (ahora `warmup_steps` < 1
   es fracción); `load_dataset("json")` corrompe los argumentos de las llamadas
   (Arrow unifica tipos), por eso el JSONL se lee a mano; tqdm rompe el lector de
   líneas de docker-agent (desactivado).
7. **Convertir a GGUF:** `convert_lora_to_gguf` necesita el repo **sin
   cuantizar** (`…-bnb-4bit` falla) y no sabe mapear el LoRA de los expertos de un
   MoE (26B).
8. **Datos que el entrenador manda al hub:** NaN en las métricas (pasa si la loss
   no se puede calcular) rompía el JSONB de Postgres y el pod reenviaba los
   eventos en bucle; desde la 0.175.9 se guardan como `null`.
9. **Al reanudar,** la estimación de tiempo restante debe contar solo los pasos
   de esta sesión (arreglado en el entrenador).

## Medir sin razonamiento

Un perfil con `request_defaults.reasoning_effort = "off"` apaga el razonamiento
en llama.cpp (oCabra lo traduce a `chat_template_kwargs.enable_thinking=false` y
`reasoning_effort=none`), pero **el cuerpo del cliente gana a los valores del
perfil**: Corrala manda su propio `reasoning_effort` (low/medium/none según la
petición) y encendía el razonamiento del v1, que se desbocaba. Desde la 0.178.0,
`request_defaults.enforce = ["reasoning_effort"]` fija el valor: verificado con
`reasoning_effort: "high"` en la petición (0 caracteres de razonamiento; el
perfil normal razona). Es también la forma de servir un LoRA entrenado sin
razonamiento sin que un cliente lo rompa.

## Resultado sin razonamiento (1d2f4e10, llamacpp_mks efbf556)

| Suite | Base con razonamiento (48cbf867) | Base sin razonamiento | LoRA v1 sin razonamiento |
|---|---|---|---|
| BFCL non-live | 79,6 | 81,2 | **84,8** |
| · paralelo | 71,5 | 80,0 | **89,0** |
| · irrelevancia | 72,5 | 80,4 | **88,3** |
| · simple | 93,3 | **94,3** | 87,0 |
| IFEval strict prompt | **93,0** | 89,5 | 82,4 |
| Fulcrum orquestación (perfectas) | 0/5 | **5/5** | 0/5 |
| Corrala glados_routing (pass) | **85,7 %** | 81 % | 23,8 % |
| Fuentes (grounded) | **83 %** | 33 % | 44 % |
| Capacidades (overall) | **92,6 %** | 83,3 % | (repetida aparte, 2744f40f) |
| Documentos | 100 % | 100 % | 100 % |

- El v1 aprende lo que se le enseña (paralelo +9, irrelevancia +8 en BFCL) pero
  **olvida el resto**: Fulcrum 5/5 → 0/5 (bucles, el doble de llamadas), Corrala
  81 % → 24 %, IFEval −7. Especialización estrecha con LR 2e-4.
- La base **sin razonamiento** es igual o mejor que con él en BFCL y Fulcrum
  (0/5 → 5/5 perfectas) y mucho más rápida; pierde en IFEval, Corrala, fuentes
  y capacidades (cálculo 89 % → 44 %). La Final con razonamiento se hizo con
  oCabra 0.169.1: confirmar antes de cambiar cómo se sirve.

## Resultado del v3 (Final 91ddcb06, mismo pod y servido para los dos)

| Suite | Base | v3 |
|---|---|---|
| BFCL non-live | 79,5 | **83,1** |
| · paralelo | 72,0 | **86,0** |
| · irrelevancia | 71,3 | **82,1** |
| · simple | **93,3** | 90,8 |
| Capacidades | 94,4 % | **96,3 %** |
| Documentos | 100 % | 100 % |
| IFEval strict prompt | **93,5** | 88,9 |
| Corrala glados_routing | **81 %** | 76 % |
| Fuentes (grounded) | **89 %** | 44 % (se abstiene de más: 33 % frente a 11 %) |
| Fulcrum orquestación | **5/5 completas, 2–3 perfectas** | 0/5 completas, capacidad 29 % frente a 94 % |

- El razonamiento se conserva (prueba 8/8, sin 500, capacidades sube) y las
  dos debilidades buscadas mejoran mucho (paralelo +14, irrelevancia +11).
- Pero **sigue olvidando la orquestación larga**: en Fulcrum corta antes (10,8
  turnos frente a 16), hace más llamadas, se salta fases y no termina ninguna;
  sin bucles. Ninguna fuente trae conversaciones de agente largas con fases:
  aprende «petición → llamadas → respuesta» y lo aplica donde no toca.
- El 24 % de «no puedo» sigue empujando a negarse (fuentes).
- **No se promueve.** Comparado con la Final sin razonamiento: la base con
  razonamiento de esta Final (servido de hoy) ya hace 5/5 en Fulcrum; el 0/5 de
  la Final 48cbf867 era en buena parte de la versión de oCabra (0.169.1).

### Por qué los LoRA no terminan Fulcrum (capturas del 06/12)

Comparando las capturas de Fulcrum de la base (91ddcb06), el v3 y el v4
(56039078), por repetición:

| | Base | v3 | v4 |
|---|---|---|---|
| Turnos con razonamiento | ~25 % (mediana 0 caracteres) | 100 % | 100 % |
| Razonamiento máximo en un turno | 3k–8k caracteres | hasta 27k | 23k–26k |
| `check_agent` por repetición | 0–1 | 4–18 | 22–47 |
| `send_to_agent` (lo esperado: 10) | 10 | 1–11 | 3–10, a sesiones equivocadas |
| Mensajes que repiten uno anterior | 0 | 0–7 | 0–8 |
| Contexto máximo | 16–17k tokens | 10–23k | 20–47k |

- La base piensa solo en los turnos que lo necesitan, espera los avisos de
  Fulcrum y responde a cada uno con exactamente una acción.
- Los LoRA piensan en todos los turnos y a veces se desbocan, **sondean**
  (`check_agent` en bucle a las tres sesiones en vez de esperar el aviso),
  mandan fases a la sesión equivocada y repiten mensajes antiguos («He lanzado
  las 3 primeras runs…» en mitad del flujo). El contexto crece hasta 47k tokens,
  muy por encima de los 8k entrenados, y el modelo se pierde.
- Origen probable: las trazas son de otros modelos (DeepSeek, Qwen, GLM) que
  razonan en cada turno y «comprueban el estado» por costumbre. Con un 75–80 %
  de ejemplos con razonamiento, el LoRA aprende a razonar siempre y a su
  manera, no a la de Gemma.
- Ojo: en la Final base, 3 de las 5 repeticiones de Fulcrum fallaron por el
  túnel con el pod (reinicios del api): su «5/5» se apoya en 2 repeticiones
  completas.

**Para un v5** (no lanzado): autodestilación. Generar las respuestas con la
propia gemma4:12b (con razonamiento cuando ella lo use) para los prompts de la
mezcla, quedarse con las correctas (rechazo contra la respuesta de referencia)
y entrenar con eso; así se corrige el formato de las llamadas sin cambiar cómo
y cuánto razona. Alternativa más barata: quitar el razonamiento de los turnos
tras un resultado de herramienta y descartar trazas de más de ~2k caracteres.

### Ideas para un v4

1. Conversaciones de agente largas y multiturno de fuentes públicas
   (Nemotron-SFT-Agentic-v2 `customer_service`, APIGen-MT, multiturno de
   Toucan), no de las capturas de Fulcrum/Corrala: entrenar con los escenarios
   del benchmark lo contamina y ya no sirve para medir.
2. Entrenar más suave (LR 5e-5 o la mitad de pasos) y guardar varios
   checkpoints para medir cuál olvida menos.
3. Menos «no puedo» (~10 %) e irrelevancia por preferencias (When2Call RPO).

## v3

Lo aprendido, aplicado (0.177.0):

- Receta `tool-calling-v3-15k`: `reasoning_share` 0,75 (build_mix reparte
  primero la parte con razonamiento y rellena el resto sin él; las estadísticas
  dicen la cuota conseguida y lo que faltó por categoría). Nemotron v4 sin el
  filtro de paralelas: es la fuente que trae razonamiento en todas sus filas
  (openeurollm ~16 %, Toucan y When2Call nada). «No llamar o preguntar» baja al
  24 %.
- **Historial en modo «pensando»:** la plantilla quita el razonamiento de los
  turnos anteriores del asistente y los pinta sin bloque de pensamiento (como al
  servir). Se estaban entrenando, y enseñaban a contestar sin pensar en modo
  «pensando» (en el v2, ~400 turnos frente a ~2.700 con razonamiento). Desde la
  0.177.1 se entrena solo el último turno de esas conversaciones (verificado con
  el tokenizador real).
- `train.py` prueba el modelo al terminar, en los dos modos y a temperatura 1
  (`report.smoke`): bucles del canal, bloque vacío, rechazos, llamadas de más o
  de menos, JSON roto. Sin `smoke.ok` no se lanza Final.
- Entrenar con bf16 sin GC y batch automático en H100, LR 1e-4 (la mitad), y
  ~1200 pasos.

## Resultado del v4 (Final 56039078; base y v3 de 91ddcb06)

| Suite | Base | v3 | v4 |
|---|---|---|---|
| BFCL non-live | 79,5 | **83,1** | 78,7 |
| · paralelo | 72,0 | **86,0** | 72,0 |
| · irrelevancia | 71,2 | 82,1 | **83,8** |
| Capacidades | 94,4 % | **96,3 %** | 92,6 % |
| IFEval strict prompt | **93,5** | 88,9 | 89,6 (4 % truncadas) |
| Corrala | **81 %** | 76 % | 67 % |
| Fuentes | **89 %** | 44 % | 78 % |
| Fulcrum completas | **5/5** (2 reps válidas) | 0/5 | 0/5 |

El v4 recupera fuentes y gana irrelevancia, pero pierde el paralelo del v3
(LR la mitad, menos pasos y un 23 % de conversaciones de agente sin llamadas en
paralelo) y sigue sin terminar Fulcrum.

## Resultado del v5 (Final 56250326; base y v3 de 91ddcb06, v4 de 56039078)

| Suite | Base | v3 | v4 | v5 |
|---|---|---|---|---|
| BFCL non-live | 79,5 | 83,1 | 78,7 | **87,9** |
| · simple | 93,2 | 90,8 | 93,2 | **94,2** |
| · paralelo | 72,0 | 86,0 | 72,0 | **91,0** |
| · paralelo múltiple | 78,0 | 83,5 | 78,0 | **90,5** |
| · irrelevancia | 71,2 | 82,1 | **83,8** | 75,4 |
| Capacidades | 94,4 % | **96,3 %** | 92,6 % | **96,3 %** |
| IFEval strict prompt | 93,5 | 88,9 | 89,6 | **93,7** |
| Fuentes | **89 %** | 44 % | 78 % | 83 % |
| Corrala glados_routing | **81 %** | 76 % | 67 % | 71 % |
| Fulcrum completas | **5/5** (2 válidas) | 0/5 | 0/5 | 3/5 |

**La autodestilación funciona:** con 587 correcciones ancladas en el estilo de la
propia base se gana más en llamadas (todas las categorías de BFCL, sin perder
las simples) que con 15.000 ejemplos de otros modelos, y por primera vez no se
pierde nada general (IFEval y capacidades iguales o mejores). Lo que queda por
debajo de la base son las tareas de agente.

**Por qué (capturas de Fulcrum del v5):** tras un resultado de herramienta la
base no razona nunca (0 de 37 turnos) y el v5 razonaba siempre (138 de 138,
mediana 2.848 caracteres), con 18–62 `check_agent` por repetición. Causa: al
servir, la plantilla de Gemma 4 deja el prompt en `<|channel>thought\n` tras un
resultado de herramienta, pero el texto de entrenamiento pasaba directamente a
la respuesta cuando la base no había razonado; el LoRA nunca aprendió a cerrar
ese bloque y lo rellenaba. Afecta a todos los LoRA desde el v1. Arreglado en
0.181.4 (`open_thought_after_tools` + se entrena solo el cierre `<channel|>`),
comprobado con el tokenizador real; el v6 es el v5 con ese arreglo.

## Resultado del v6 (Final edd8a828)

| Suite | Base | v5 | v6 |
|---|---|---|---|
| BFCL non-live | 79,5 | **87,9** | 86,6 |
| Capacidades | 94,4 % | **96,3 %** | **96,3 %** |
| Documentos | 100 % | 100 % | 100 % |
| IFEval strict prompt | 93,5 | **93,7** | 92,1 |
| Fuentes | **89 %** | 83 % | 78 % |
| Corrala glados_routing | **81 %** | 71 % | 47,6 % |
| Fulcrum completas | **5/5** (2 válidas) | 3/5 | 1/5 |

**Lo que cambió el arreglo:** tras un resultado de herramienta el v6 ya no razona
(0 de 166 turnos de Fulcrum, como la base; el v5, 138 de 138), y bajaron los
`check_agent` (5–16 por repetición, v5 18–62) y los mensajes repetidos. **Pero**
dejó de razonar también ante los avisos de Fulcrum (18 de 52, mediana 0; la base
razona en 18 de 33 con ~1.000 caracteres), que es donde decide en qué fase está
cada run: recibe «la sesión X ha terminado» (fase 1), comprueba con
`docker compose ps`/`curl`, declara «FASE 3 TERMINADA» y lanza la siguiente run,
saltándose las fases 2 y 3 (0 `send_to_agent` en 2 de 5 repeticiones). En BFCL,
en cambio, razona más que el v5 (mediana 399 tokens de salida frente a 124;
máximo 16.730).

**Conclusión:** con un LoRA tan pequeño, *cuándo* razona el modelo decide
Fulcrum, y es muy sensible a cómo se pinta el texto de entrenamiento. El v5 es
el mejor LoRA (mejor que la base en llamadas y capacidades, igual en IFEval,
por debajo en tareas de agente). Para la próxima: en vez de cerrar el bloque
vacío en todos los turnos tras herramienta, dejar que la base decida también
ahí (generar esos turnos con el prompt abierto como al servir y conservar su
traza, vacía o no), y vigilar el razonamiento ante avisos/mensajes del sistema.

## v4 y v5

**v4 (conversaciones de agente largas, menos rechazos):** arregla el
sobre-rechazo (fuentes 44 → 78 %) pero Fulcrum sigue en 0/5 y Corrala baja a
67 %. Meter más datos públicos de agente no corrige la causa: el estilo de
razonamiento aprendido de otros modelos (sección anterior).

**Lecciones nuevas:**

- **Batch automático y relleno:** la sonda elige el mayor batch que *cabe*,
  pero con longitudes muy dispares (agente 5–8k, resto 0,4–2k tokens) un batch
  de 8 se rellena hasta el más largo y va 2,4× más lento que batch 1 ×
  acumulación 8. Pendiente: que el batch automático tenga en cuenta la
  dispersión de longitudes (o usar packing / padding-free).
- **Cuota de razonamiento:** una fuente que trae razonamiento en todas las filas
  dejaba la categoría corta (2.625 de 3.500) porque el 25 % «sin razonamiento»
  no tenía de dónde salir; arreglado en 0.179.1 (rellena en los dos sentidos).
- **La nube comunitaria de RunPod** no tuvo H100/H200/A100 en toda la noche; la
  segura (3,19 $/h la H100 NVL) sí.

**v5: autodestilación** (`backend/training/self_distill.py`, 0.181.0). En vez
de entrenar con las respuestas de otros modelos, el último turno de cada
ejemplo lo escribe gemma4:12b servida por oCabra (mismo muestreo que en
producción): si acierta, se queda su respuesta con su razonamiento (o sin él si
decidió no razonar); si falla, se le da una nota interna con la acción correcta,
razona hacia ella y se queda ese razonamiento con la respuesta de referencia
(se descarta si menciona la nota); un 20 % se pide sin razonar y, si falla, va
la referencia sin razonamiento. Cada ejemplo lleva `thinking` para entrenarse
en el modo en que se generó. En la prueba de 60, la base razonaba solo en la
mitad de los turnos y con trazas de ~85 caracteres de mediana: es exactamente
el comportamiento que el LoRA no debe perder.

**Selección para el v5:** de los 7.494 aceptados, el 92 % son aciertos de la base
(su propia respuesta): entrenar con todos apenas movería el modelo. Se usan
todas las correcciones (587) y 3 aciertos de la base por corrección y categoría
como ancla (mínimo 150; 500 en `agent`, las conversaciones largas que sostienen
el comportamiento de agente). Resultado: 2.883 ejemplos, 47 % con traza de
razonamiento (la de la propia base, mediana 0 caracteres: decide no razonar en
la mitad de los turnos). En `agent` la base solo falló 7 de ~1.600: sobre esas
conversaciones ya hace lo correcto.

**Incidentes de la generación:** los procesos lanzados desde la sesión morían
en cada reinicio de la sesión (también con `setsid nohup`); se movieron a
contenedores Docker propios. Esos contenedores, hechos con la imagen del api,
heredaban sus etiquetas de compose y docker-agent tomó uno por el api (la
construcción del dataset falló con «the api has no mount at /data/training»);
arreglado en 0.181.3. Un contenedor aparte apagó cada nodo de generación al
terminar su mitad.

## Pendiente

- Resultado de la Final sin razonamiento (1d2f4e10) y del v3.
- **Versión de llama.cpp en los pods:** las Finals base (48cbf867) y sin
  razonamiento (1d2f4e10) midieron con llamacpp_mks efbf556. Desde el 05/12
  03:03 UTC la etiqueta `ocabra-backends:llamacpp_mks` apunta a e9632e19b
  (upstream b13002 + Qwen 4); la anterior es la inmutable de efbf556. Para la
  Final del v3: fijar la etiqueta vieja o repetir la base en la misma batería.
- Preferencias de When2Call (RPO) para la irrelevancia; llama.cpp más nuevo que
  efbf556 por el parser peg-gemma4.
- E2B con la imagen core-926: loss 0/NaN sin explicar.
- 26B: LoRA sin expertos o fusionar y cuantizar.
- Borrar `/docker/ai-models/ocabra/models/huggingface/unsloth--gemma-4-12b-it-GGUF--Q4_K_M`
  (7 GB, solo se bajó para la prueba de la base).
