# Palabras de activación (microWakeWord → ESPHome) como tipo de entrenamiento

Estado: prueba de concepto hecha fuera de la api (06/12). Este documento recoge
lo aprendido y propone la integración y la UI guiada.

## Qué se entrena y para qué

Un modelo `micro_wake_word` de ESPHome: un `.tflite` cuantizado de ~60 KB más un
manifiesto JSON (umbral, ventana, arena). El ESP32 lo descarga desde una URL al
compilar. El modelo no sabe idiomas: reconoce un patrón acústico, así que la
calidad depende de lo parecidas que sean las muestras a la gente real.

## Lo que demostró la prueba de concepto («Oye Cabra», español)

| Ronda | Positivos | Voces no vistas (clips limpios, umbral 0,95) | FA/h con habla real |
|---|---|---|---|
| 1 | 4.469: 6 voces Piper es + LibriTTS anglicado | AR 30 %, CL 50 %, CO 67 %, rioplatense Piper 1 % | 0,46 @0,96 |
| 2 | + 3.551 clones de 129 locutores reales | AR/CL/VP/MLS 100 %, CO 96 %, rioplatense 75 % | 0,59 @0,99 · 1,9 @0,95 |
| 3 | igual que 2; 25k pasos, más peso a negativos | (en curso) | |

Lecciones:

- Con pocos locutores el modelo memoriza timbres: **la variedad de voces es lo
  que decide**. Clonar locutores reales (Qwen3-TTS Base / Chatterbox
  multilingüe) con audio de corpus abiertos lo resolvió.
- Voces Piper es rotas (mls_10246, mls_9972, ald-medium) y el generador inglés
  de LibriTTS solo sirve con fonemas «anglicados».
- Un filtro con el STT de oCabra descarta lo ininteligible (~25 % en Piper/LibriTTS,
  ~2 % en clones).
- Qwen3-TTS necesita `max_new_tokens` o alguna generación no termina.
- El coste de la variedad son falsas activaciones: hay que equilibrar con
  negativos (casi palabras, habla del idioma) y más pasos.

## Datos que intervienen (y su licencia)

| Conjunto | Uso | Licencia | Tamaño |
|---|---|---|---|
| Negativos precomputados microWakeWord | negativo | CC BY-NC 4.0 | ~18 GB |
| MIT RIR | reverberación | uso de investigación | 270 ficheros |
| FMA xsmall, AudioSet (1 trozo) | ruido de fondo | mixta, no comercial | ~350 MB |
| MLS español (dev/test) | negativo + medida FA/h + voces | CC BY 4.0 | ~2 GB |
| Google crowdsourced AR/CL/CO | voces de referencia (acentos) | CC BY-SA 4.0 | ~7 GB |
| VoxPopuli es | voces de referencia | CC0 | 1–4 GB |
| Voces Piper | positivos | según voz (MIT/CC) | ~60 MB/voz |
| Grabaciones del usuario | positivos, prueba y FA/h reales | del usuario | — |

## Integración

- `training_jobs.task` (`lora` | `wakeword`) y parámetros por tipo; los trabajos
  `wakeword` no tienen dataset de `build_mix` ni modelo servido.
- Imagen propia `ocabra-wakeword-trainer` (TensorFlow + piper-sample-generator)
  elegida por tipo en `docker-agent` (`training.run` con `kind=wakeword`).
- Voces clonadas y filtro STT **a través de la API de oCabra** (Qwen3-TTS Base y
  Chatterbox multilingüe como modelos normales, `reference_audio` ya existe en
  `/v1/audio/speech`): el scheduler gestiona la GPU y no hay imágenes de TTS
  aparte. Requiere instalar esos modelos y arreglar el worker de Chatterbox (hoy
  carga el modelo inglés).
- Biblioteca de recursos en `data/training/wakeword/cache` (descargas una vez,
  compartidas entre trabajos).
- Resultado servido en `/wakewords/<id>/<token>.json` + `.tflite` (URL estable
  sin cabecera de auth: ESPHome no la envía; el token en la ruta la hace no
  adivinable). Regla `handle /wakewords/*` en Caddy.
- Etapas reanudables (como la PoC: `.ok` por etapa) para repetir solo el final.

## UI guiada (pestaña «Palabras de activación» en Entrenamiento)

```mermaid
flowchart LR
  A[1. Palabra] --> B[2. Voces sintéticas]
  B --> C[3. Tus muestras]
  C --> D[4. Negativos y ruido]
  D --> E[5. Entrenar]
  E --> F[6. Resultado y ESPHome]
  F -. iterar .-> B
```

1. **Palabra**: frase, variantes de pronunciación (p. ej. «oshe cabra»), idioma.
   Escucha inmediata con 3–4 voces y los fonemas. Avisos: muy corta (<3
   sílabas), palabra común, parecida a otras. Casi palabras sugeridas y
   editables.
2. **Voces sintéticas**: fuentes con casilla y contador estimado: voces Piper
   del idioma (las rotas ocultas), LibriTTS anglicado, **locutores clonados**
   (elegir corpus/acentos: España, Argentina, Chile, Colombia…, n.º de
   locutores). Botón «Generar y escuchar 10» antes de lanzar.
3. **Tus muestras**: grabar en el navegador al estilo Wake Word Collective
   (indicador verde, moverse por la habitación; contador por persona), subir
   WAV/ZIP, y «audio de la casa sin la palabra» para medir falsas activaciones.
   Recomendación visible: 50–200 tomas de varias personas. Se guardan como
   **conjunto reutilizable** (para esta palabra como positivos y para otras
   como negativos), con borrado explícito.
4. **Negativos y ruido**: lista de la biblioteca con tamaño, si está descargado
   y **licencia** (aviso no comercial), habla del idioma, casi palabras.
5. **Entrenar**: GPU, perfil (rápido 10k / normal 25k / a fondo 50k), meta de
   falsas activaciones por hora. Progreso por etapas (descargas → generación →
   filtro STT → características → entrenamiento → prueba) con la curva.
6. **Resultado**: curva FA/h ↔ rechazos con deslizador de umbral; tabla por
   fuente de voz (sintéticas / clonadas / tus grabaciones) y casi palabras que
   se cuelan; escuchar los fallos; URL del JSON y YAML de ESPHome para copiar.
   «Mejorar»: crea una iteración con más muestras/pasos a partir de esta.

## Decisiones (06/12)

- La UI ofrece **todos los recursos preparados** (voces Piper, LibriTTS,
  locutores clonados por acento, negativos, ruido, habla del idioma) y además
  facilita que el usuario **suba y grabe los suyos** (positivos, prueba y audio
  de la casa).
- Entrega a ESPHome: **URL con token en la ruta** y, además, **descarga** de
  `.tflite` + `.json` desde oCabra.
- **Qwen3-TTS Base y Chatterbox multilingüe se instalan como modelos de oCabra**
  para generar los clones a través de la API (y quedan disponibles en
  `/v1/audio/speech` con `reference_audio`).
- Grabaciones del usuario: conjuntos reutilizables que se guardan hasta que
  el usuario los borra (en modo `functional`; son material de entrenamiento,
  como un dataset, no tráfico). En un nodo `zero_data` la función entera
  responde 403 `zero_data_mode` (como batches y `/v1/files`) y la pestaña lo
  explica (decidido con el usuario el 06/12).

## Arquitectura (decidida 06/12)

Módulo hermano de los entrenamientos LoRA (no se mete en `TrainingJob`):

- **BD** (`db/wakeword.py`, migración 0065):
  - `wakeword_sample_sets`: muestras del usuario. `kind` = `positive` (dicen la
    palabra) | `ambient` (audio de la casa sin la palabra); `language`,
    `phrase`, `sample_count`, `total_seconds`, `speakers` (lista de nombres
    que el usuario da al grabar). Ficheros: `wakeword/samples/<id>/*.wav`
    (16 kHz mono, normalizados al subir).
  - `wakeword_jobs`: `wake_word`, `language`, `config` (JSONB, ver abajo), `gpu`,
    `status` (queued | preparing | training | completed | failed | cancelled),
    `phase`, `progress`, `curve`, `report`, `artifacts`, `public_token`, `error`,
    fechas. Ficheros: `wakeword/jobs/<id>/` (`job.json`, `samples/`,
    `features/`, `trained/`, `out/`).
- **Gestor** (`core/wakeword_manager.py`): cola (uno a la vez en local), dos
  ejecuciones por trabajo vía docker-agent `training.run`:
  - `kind=wakeword-prepare` (sin GPU, `--network=container:<api>`): recursos,
    Piper/LibriTTS, clones y filtro STT llamando a `127.0.0.1:8000` con la
    una clave temporal **del usuario que encarga el trabajo** (sus permisos,
    sus estadísticas, su grupo si encargó con clave de grupo; caduca en 12 h
    y se borra al acabar; decidido el 06/12 en lugar de un usuario de servicio
    administrador; nunca la de benchmarks), muestras del
    usuario ya copiadas por el gestor a `samples/user/` y `samples/ambient/`.
  - `kind=wakeword-train` (GPU, TF con tope de memoria ~7 GB, así que se
    reserva solo eso con `lock_vram`, no la tarjeta entera): características,
    entrenamiento, exportación y **evaluación por fuente** (sintéticas no
    vistas, clones no vistos, grabaciones del usuario reservadas, casi
    palabras) en clips limpios.
- **Caché** de recursos en `settings.wakeword_cache_host_dir` (ruta del host,
  montada en `/cache/wakeword`); vacío = `<training>/cache/wakeword`. En el hub
  apunta al disco grande.
- **Imagen** `settings.wakeword_training_image` (Dockerfile en
  `backend/training/wakeword/`).

### `config` de un trabajo

```json
{
  "phrases": ["oye cabra"],
  "adversarial_phrases": ["oye cobra", "hoy cabra"],
  "sources": {
    "piper": {"enabled": true, "count": 3000, "voices": "all"},
    "libritts": {"enabled": true, "count": 3000},
    "clones": {"enabled": true, "engines": ["qwen3-tts-1.7b-base", "chatterbox-multilingual"],
               "corpora": ["mls", "voxpopuli", "google-ar", "google-cl", "google-co"],
               "per_speaker": 20, "holdout_share": 0.15},
    "user_sets": ["<uuid>"],
    "user_holdout_share": 0.3
  },
  "negatives": {"official": true, "speech_language": true, "ambient_sets": ["<uuid>"],
                "adversarial_per_speaker": 6},
  "stt_filter": true,
  "train": {"preset": "normal", "steps": 25000, "negative_class_weight": 35,
            "adversarial_weight": 10},
  "target_faph": 0.5
}
```

### API (`/ocabra/training/wakeword/*`, rol `model_manager`)

| Método y ruta | Qué hace |
|---|---|
| `GET resources` | Catálogo: voces Piper del idioma (rotas fuera), LibriTTS, corpus de locutores con acento, nº de locutores, negativos/ruido con tamaño, licencia y si están en caché; motores TTS de clonación instalados |
| `POST preview` | `{phrase, language, source, voice?/engine?/corpus?, count≤6}` → clips WAV (base64) para escuchar antes de lanzar |
| `GET/POST/DELETE sample-sets[/{id}]` | Conjuntos de muestras del usuario |
| `POST sample-sets/{id}/files` | Subida multipart de WAV/MP3/OGG/WEBM o un ZIP; también la toma del grabador del navegador (`speaker` opcional) |
| `GET sample-sets/{id}/files`, `GET …/files/{name}`, `DELETE …/files/{name}` | Listar, escuchar y borrar tomas |
| `GET/POST jobs`, `GET jobs/{id}`, `POST jobs/{id}/cancel`, `DELETE jobs/{id}`, `GET jobs/{id}/log` | Trabajos |
| `POST jobs/{id}/iterate` | Trabajo nuevo a partir de otro con cambios |
| `GET jobs/{id}/download/{tflite,json,zip}` | Descarga de los ficheros |
| `GET /wakewords/{id}/{token}/{slug}.json` y `.tflite` | Público para ESPHome (sin auth; token en la ruta). Regla en Caddy |

## Orden de trabajo

1. TTS en oCabra: instalar backend y modelo Qwen3-TTS Base; worker de
   Chatterbox con el modelo multilingüe (`mtl_tts`) y `language_id`; tope de
   tokens en Qwen.
2. Backend: `training_jobs.task`, tipo `wakeword` en `docker-agent`, imagen
   del entrenador, biblioteca de recursos, colecciones de muestras del usuario
   (subida/grabación), clones y filtro STT por la API, artefactos y rutas
   `/wakewords/*` (+ Caddy).
3. Frontend: pestaña y asistente de 6 pasos; grabador en el navegador.
4. Tests, versión, changelog (endpoints nuevos) y documentación.

## Segunda tanda (decidida con el usuario el 07/12)

Lecciones del primer trabajo real («Oye Glados», 06–07/12): los clones vía API
iban a ~0,15 clips/s (Chatterbox recalcula la voz en cada petición y comparte
la 3060 con producción) y sus cargas expulsaron modelos de producción (Whisper,
qwen3-embedding:4b), con cortes de 1–2 min.

1. **Clones por la API como trabajo de fondo** (no dentro del contenedor):
   prioridad baja frente al tráfico de usuarios, sin expulsar modelos de
   producción (esperar o usar solo VRAM libre), pausa cuando el tráfico
   compite (como lotes y benchmarks) y elección de la GPU con recursos libres.
   Las mejoras de velocidad van a la API para que las aprovechen todos.
2. **Caché de voz en los workers TTS** (Chatterbox y Qwen3-TTS) por huella del
   audio de referencia.
3. **«Mejorar» sin regenerar**: reutilizar las muestras generadas entre
   trabajos de la misma frase/idioma.
4. **Pods**: dejarlo preparado (empaquetado del trabajo y del caché) para
   entrenar en RunPod como los LoRA, sin implementarlo aún.
5. **Casi palabras sugeridas por un LLM** de oCabra.
6. **Probar el modelo en el navegador** (TFLite WASM + micrófono).
7. **Grabación guiada** (sesiones por persona, indicaciones, control de calidad
   de cada toma).
8. **Tiempos estimados reales** por etapa y GPU (ritmos medidos).
9. **Guardar el umbral** elegido en el manifiesto servido.
10. **Log limpio** (sin ruido de onnxruntime; hecho en 27d0f12f).

### Contratos de la segunda tanda (07/12)

**Clase de petición «de fondo»** (A):
- `api_keys.request_class` = `interactive` (defecto) | `background` (migración 0066).
  Crear/editar claves acepta el campo; las temporales de palabras de activación
  nacen `background`.
- Una petición con clave `background`, en cualquier endpoint (también
  `/v1/audio/*`): cede el turno a peticiones interactivas del mismo modelo; no
  expulsa nada cargado (`allow_pressure_eviction=False`); si el modelo no está
  cargado, solo se carga en VRAM libre, en la GPU con más hueco sin lock de
  servicio; si no cabe o hay tráfico interactivo compitiendo por ese
  modelo/GPU, responde **503** `{"error": {"code": "background_waiting",
  "message": …}}` con `Retry-After`.
- El entrenador reintenta sin límite de tiempo mientras reciba
  `background_waiting` y emite `@@ {"event":"progress","stage":…,"waiting":
  {"reason": "…", "since": <epoch>}}`; el gestor lo guarda en
  `job.progress.waiting` (se borra al reanudar).
- Reserva de GPU del entrenamiento: `config.train.gpu_policy` =
  `free_only` (defecto: espera a que haya VRAM libre sin expulsar; mientras,
  `progress.waiting`) | `make_room` (comportamiento anterior).

**Caché de voz en workers TTS** (B): Chatterbox y Qwen3-TTS guardan, por huella
SHA-256 del audio de referencia (+ texto), lo que preparan de la voz (conds /
voice_clone_prompt). LRU de 64 entradas. Sin cambios de API.

**Funciones nuevas de palabras de activación** (C), todas bajo
`/ocabra/training/wakeword/`:
| Método y ruta | Cuerpo / respuesta |
|---|---|
| `POST near-misses` | `{phrase, language}` → `{suggestions: [str]}` (LLM de oCabra con las credenciales de quien pregunta; filtra la propia frase y duplicados) |
| `POST estimate` | `{config, gpu}` → `{stages: [{stage, seconds}], total_seconds, basis}` (ritmos medidos de trabajos anteriores en esa GPU; si no hay, valores por defecto) |
| `PATCH jobs/{id}/cutoff` | `{probability_cutoff, sliding_window_size?}` → el trabajo; reescribe el manifiesto servido y anota `report.served_cutoff` |
| `POST jobs/{id}/test` | multipart `file` (≤15 s) → `{probabilities: [[t_s, p]], detections: [t_s], cutoff, window}` (inferencia del `.tflite` en el api) |
| iterar | `config.reuse_samples_from: <job_id>` (por defecto el padre): reutiliza `samples/` (y `features/` si la configuración de muestras no cambia) |
- Pods (preparado, sin implementar): función que empaqueta un trabajo (scripts,
  `job.json`, muestras del usuario) y documento de qué faltaría.

**Interfaz** (D): unificación de Entrenamiento (fases 1–3 de la revisión del
07/12) + grabación guiada + panel «Probar con tu voz» (`jobs/{id}/test`) +
sugerencias de casi palabras + estimación + guardar umbral + aviso de espera
(`progress.waiting`) + selector `request_class` al crear claves.


### Entrenar en pod: qué falta (07/12)

Preparado: `WakewordManager.pod_bundle(job_id)` prepara la carpeta del trabajo
y deja un `.tar.gz` con los scripts del entrenador, `job.json` y las muestras
del usuario (`samples/user`, `samples/ambient`), más `bundle.json` con lo que
la caché debe tener (`wakeword_planning.CACHE_REQUIREMENTS`). No lleva la
caché ni lo generado. Nada lo llama todavía. Falta:

1. **Caché en un volumen de red** (como los network volumes de RunPod de los
   LoRA): ~20 GB (negativos de microWakeWord, MLS, ruido, RIR, generador
   LibriTTS, voces Piper, referencias de locutores). Se llena una vez con
   `wakeword_train.py --stop-after assets` en un pod barato y se monta en
   `WAKEWORD_CACHE` en los siguientes. Ojo a la licencia no comercial de
   parte (los negativos): el volumen es del usuario, no se redistribuye.
2. **Equivalente a `pod_runner`**: imagen `ocabra-wakeword-trainer` publicada
   en GHCR y un arranque que descargue el paquete (URL firmada del hub),
   ejecute `wakeword_train.py --job job.json` sin `--stop-after` y reenvíe
   los eventos `@@`.
3. **Preparación en el pod**: los clones y el filtro STT llaman a la API;
   desde un pod sería por el túnel de federación con la clave temporal (clase
   `background`) o con TTS/STT propios en el pod. Lo más simple: preparar en
   el hub (`wakeword-prepare`, como ahora) y mandar al pod solo
   características + entrenamiento, empaquetando también `samples/` (cientos
   de MB) en lugar de la caché entera.
4. **Eventos y artefactos de vuelta** como los endpoints de pod de los LoRA:
   `POST …/events` (progreso, curva, `stage_seconds`) y subida de `out/`
   (`.tflite`, `.json`, `report.json`) autenticados con un token por
   trabajo; el gestor lo trata igual que `_finalize` local.
5. **Coste y tope de horas** (`training_pod_max_hours`) y limpieza del pod al
   acabar o fallar, reutilizando el vigilante de los LoRA.

### Notas de la segunda tanda (C, 07/12)

- Incidente Chatterbox multilingüe: T3 llegó a muestrear el token acústico
  6925 para un S3Gen de vocabulario 6561. El helper importado por ``mtl_tts``
  solo recortaba SOS/EOS y el embedding CUDA terminaba en
  ``device-side assert``. Corregido en oCabra filtrando todos los IDs fuera de
  rango antes de S3Gen; la generación de clones Chatterbox pasa además a un
  único vuelo y espera explícitamente los reinicios CUDA. Una preparación
  cortada por un reinicio de la API vuelve a cola y conserva sus WAV; solo la
  fase TensorFlow, sin checkpoint reanudable, se marca como fallida.

- `wakeword_eval` usaba un solo `Model` para todos los clips y el modelo es
  de streaming: cada clip heredaba el estado del anterior (una casi palabra
  daba 0,87 detrás de otra y 0,002 sola; la primera casi palabra heredaba la
  última positiva). Ahora cada clip empieza con un modelo nuevo calentado con
  1 s de silencio. En oye-cabra3 (umbral 0,98): casi palabras que se cuelan
  6,25 % → 1,5 %; voces sintéticas no vistas 40 % → 33 %; clones no vistos
  97,8 % → 94,1 %. Las cifras de trabajos anteriores eran optimistas en
  recall y pesimistas en casi palabras.
- `POST jobs/{id}/test` usa la misma inferencia (ai-edge-litert +
  pymicro-features en el api): coincide con `wakeword_eval` hasta 2·10⁻⁵ con
  el mismo audio; con la conversión de ffmpeg del api, < 0,003.
- Tiempos por etapa en `report.stage_seconds` (sin la espera de GPU entre
  preparar y entrenar; incluyen las esperas `background_waiting` de los
  clones). La estimación aprende un factor medido/previsto por etapa.

## Placas grabadoras (09/12)

Firmware ESPHome `firmware/wakeword-recorder` (componente `ocabra_recorder`), un YAML por
placa, publicado con `backend/scripts/build-wakeword-firmware.sh <placa>` en
`<datos>/training/wakeword/firmware/<placa>/`. La interfaz lo instala por WebSerial con una
partición NVS propia (WiFi, URL, token y, en montajes con INMP441, pines y LED).

| Placa | Avisos | Estado |
|---|---|---|
| ESP32-S3-BOX-3 | pantalla: logo, estado y vúmetro | probada |
| Waveshare ESP32-S3-AUDIO | anillo de 7 LEDs; botón del centro | compila, sin probar |
| M5Stack Atom Echo | LED RGB; botón | compila, sin probar |
| ESP32 / ESP32-S3 + INMP441 | LED elegido (simple o RGB); BOOT | compila, sin probar |

Código de luces (igual en todas): sin configurar morado parpadeando · sin WiFi rojo lento ·
conectando ámbar respirando (parpadeo rápido en LED simple) · conectada verde tenue, o
vúmetro con el medidor activo · cuenta atrás de una toma 3 destellos blancos · grabando rojo
fijo · activación en la prueba en directo destello azul. El botón pide una toma.

Ganancia: `POST /devices/{id}/gain` cambia la analógica del ES7210 (o la digital ×) y la
placa la guarda; `/measure` + `/advice` aconsejan con silencio, palabra a 1 m y a 3 m. La
ganancia con la que se graba es la que hay que poner en el YAML del dispositivo.

Guion de grabación (sugerido por un usuario, «Oye Pepe»): A cerca ×10 variando el tono, B
lejos ×10, D frases parecidas (conjuntos `near_miss`: 70 % a casi palabras de entrenamiento,
30 % aparte → fuente `user_near_misses` de la evaluación), E ruido de la casa 15–30 min,
F susurrando ×5 opcional. «Palabra + orden» no se entrena (microWakeWord aprende con la
palabra al final del clip): se prueba en directo. Las tomas propias se recortan al entrar
al entrenador (`trim_take_file`).
