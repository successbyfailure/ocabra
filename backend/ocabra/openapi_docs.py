"""The ``/docs`` API description and the OpenAPI schema customization.

``_API_DESCRIPTION`` is the prose shown at the top of Swagger; a test
(``test_la_referencia_documenta_todos_los_endpoints_de_batches``) reads it and
the Batches table. ``build_openapi_schema(app)`` enriches the auto-generated
spec with the typed request schemas and the multipart / WebSocket endpoints
Swagger can't infer, and caches the result on ``app.openapi_schema``.
"""

from fastapi import FastAPI

_API_DESCRIPTION = """
# oCabra — Multi-GPU AI Model Server

Compatible con las APIs de **OpenAI** (`/v1/`) y **Ollama** (`/api/`).

Esta pagina documenta la **forma** de cada endpoint. Lo que no cubre esta en
dos paginas aparte, pensadas para quien construye sobre oCabra:

| Pagina | Para que sirve |
|--------|----------------|
| [**Changelog**](/docs/changelog) | Cambios de comportamiento entre versiones, parametros nuevos y errores corregidos. Marca con **Accion** lo que requiere tocar tu codigo. Leelo si algo dejo de funcionar, o antes de subir de version. |
| [**Modelos**](/docs/models) | Como rinde cada modelo en este despliegue: latencia, contexto util, soporte de herramientas y razonamiento. |

Ambas se sirven tambien en Markdown crudo añadiendo `.md`
([`/docs/changelog.md`](/docs/changelog.md),
[`/docs/models.md`](/docs/models.md)) — misma fuente, sin maquetar, pensado
para agentes y para `curl`. Un navegador recibe ahí la página maquetada; añade
`?raw=1` para ver el Markdown también desde él.

## Autenticacion

Todas las peticiones requieren API key en la cabecera:

```
Authorization: Bearer sk-...
```

Las API keys se crean desde el dashboard de oCabra o via la API interna.

## Modelos

El campo `model` acepta el **profile_id** del modelo (ej: `qwen3-8b`, `kokoro-82m`).
Consulta `GET /v1/models` para ver los modelos disponibles.

## Capacidades

| Capacidad | Endpoint | Backends |
|-----------|----------|----------|
| **Chat / Completions** | `/v1/chat/completions` | vllm, sglang, llama_cpp, ollama, bitnet, tensorrt_llm |
| **Embeddings** | `/v1/embeddings` | vllm, sglang, llama_cpp, ollama |
| **Text-to-Speech** | `/v1/audio/speech` | tts (Kokoro, Bark, Qwen3-TTS), chatterbox, voxtral, piper |
| **Speech-to-Text** | `/v1/audio/transcriptions` | whisper (faster-whisper, Whisper) |
| **Generacion de imagenes** | `/v1/images/generations` | diffusers |
| **Edicion de imagenes** | `/v1/images/edits` | diffusers |
| **Escalado de fotos** | `/v1/images/upscale` (multipart; devuelve la imagen o `b64_json`) | upscaler (Real-ESRGAN, UltraSharp, Remacri…) |
| **Generacion de musica** | `/v1/audio/generate` | acestep |
| **Generacion de video (con audio)** | `/v1/videos` (asincrono) | comfyui_video (LTX-2.5) |
| **Reranking** | `/v1/rerank` (cada par consulta+documento se recorta al contexto del modelo en vez de dar 400; manda un `truncate_prompt_tokens` explícito para otro tope) | vllm |
| **Scoring de pares** | `/v1/score` | vllm |
| **Pooling** | `/v1/pooling` | vllm |
| **Clasificacion de texto** | `/v1/classify` | vllm |

## Carga no interactiva: usa Batches, no `/v1/*` directo

Si no hay un humano esperando la respuesta en pantalla (automatizaciones,
backfills, transcripcion masiva, generacion de datos, agentes que lanzan
rafagas) usa **`POST /v1/batches`** en vez de pegarle directo a `/v1/chat/completions`,
`/v1/embeddings`, etc. Las peticiones sincronas compiten por los mismos slots
de GPU que usuarios reales; un script que manda miles de peticiones por esa
via puede degradar la latencia de quien si esta esperando en vivo. Los lotes
se procesan en background con prioridad mas baja que el trafico interactivo
(una peticion interactiva puede desalojar una linea de lote en curso; se
reintenta sola, no cuenta como fallo).

Flujo: sube un JSONL con `POST /v1/files` (`purpose="batch"`, una linea por
peticion: `{"custom_id", "method": "POST", "url", "body"}`) y crea el lote con
`POST /v1/batches` (`input_file_id`, `endpoint`). Consulta el progreso con
`GET /v1/batches/{id}`.

El objeto que devuelven `POST /v1/batches`, `GET /v1/batches/{id}`, `GET
/v1/batches` (lista) y `.../cancel` es el `Batch` de OpenAI, con su esquema en
la sección Schemas: `status` (`validating`, `in_progress`, `finalizing`,
`completed`, `failed`, `expired`, `cancelling`, `cancelled`),
`request_counts` (`total`, `completed`, `failed`) y, al terminar,
`output_file_id` (una línea por petición correcta) y `error_file_id` (una por
cada fallo). Los dos se leen con `GET /v1/files/{id}/content`.

**Por qué espera un lote** (extensión de oCabra). Mientras no ha terminado, el
`Batch` trae `ocabra`, con `phase` y `detail` (una frase lista para una barra de
progreso):

| `phase` | Qué pasa |
|---------|----------|
| `queued` | Hay otros lotes delante (`queue_position`); se procesan de uno en uno. |
| `starting` | Recién cogido, leyendo la entrada. |
| `loading_model` | Sus líneas esperan a que cargue el modelo; `models[].expected_wait_seconds` estima lo que queda con su tiempo de carga habitual (lo mismo que `X-Ocabra-Expected-Wait-Seconds` en una petición normal). |
| `running` | Hay líneas sirviéndose (`in_flight`). |
| `yielding_to_interactive` | Su modelo se cedió a tráfico interactivo; las líneas (`waiting`) se reintentan solas en `retry_in_seconds`. |
| `waiting_for_vram` | No había memoria de GPU libre; se reintenta enseguida. |
| `finalizing` / `cancelling` | Escribiendo los resultados / parando. |

**Límites.** Un lote admite como mucho **50 000 peticiones** por defecto
(`BATCH_MAX_REQUESTS`; cuentan las líneas no
vacías). Por encima, `POST /v1/batches` responde 400 con
`code: "batch_too_large"`, y si no hay ninguna, `code: "empty_batch"`. El fichero
de entrada tiene el tope de cualquier subida, **512 MB** (`POST /v1/files` → 413).
Una línea mal formada hace que se rechace el lote entero con un 400 que lista
hasta 20 errores (`error.errors`, con `line`, `code` y `message`). El lote
caduca a las 24 h (`completion_window`); lo no despachado para entonces sale en
`error_file_id` como `batch_expired`.

### Endpoints admitidos en lote

**oCabra admite en lotes bastante mas que el estandar de Batches de OpenAI.**
Los tres primeros son los clasicos de ese estandar; los otros nueve son
extension de oCabra. Cinco de ellos ni siquiera existen como endpoint en la API
de OpenAI (`rerank`, `score`, `pooling`, `classify` y `audio/generate`), y los
cuatro restantes son endpoints suyos que aqui ademas se pueden lotear: imagenes,
voz, transcripciones y edicion de imagenes.

| `endpoint` | Entrada de la linea | Salida de la linea |
|------------|---------------------|--------------------|
| `/v1/chat/completions` | JSON | JSON |
| `/v1/completions` | JSON | JSON |
| `/v1/embeddings` | JSON | JSON |
| `/v1/rerank` | JSON | JSON |
| `/v1/score` | JSON | JSON |
| `/v1/pooling` | JSON | JSON |
| `/v1/classify` | JSON | JSON |
| `/v1/images/generations` | JSON | **`file_id`** (imagen) |
| `/v1/audio/speech` | JSON | **`file_id`** (audio) |
| `/v1/audio/generate` | JSON | **`file_id`** (audio/musica) |
| `/v1/audio/transcriptions` | **`file_id`** (audio) | JSON |
| `/v1/images/edits` | **`file_id`** (imagen) | **`file_id`** (imagen) |

Las dos mecanicas que se salen del JSON plano:

- **Entrada binaria por referencia.** `transcriptions` y `images/edits` son
  multipart en su forma sincrona, y un binario no cabe en una linea JSON. Sube
  el fichero antes con `POST /v1/files` usando
  `purpose="batch_input_audio"` o `purpose="batch_input_image"`, y pon su id en
  el `body` de la linea: `file_id` para transcripciones; `image_file_id` y,
  opcionalmente, `mask_file_id` o `image_ref_{1,2,3}_file_id` para edicion.
- **Salida binaria por referencia.** Las respuestas de imagen, voz y musica no
  se inlinean en el JSONL de resultados: cada linea trae un `file_id` que
  descargas con `GET /v1/files/{id}/content`.

## Routers "recomendado-*": modelos que el servidor mantiene calientes

Ademas de perfiles normales (`profile_kind: execution`, un modelo concreto),
`model=` tambien acepta perfiles **router** (`profile_kind: router`): no
ejecutan nada por si mismos, enumeran `routing_targets` por prioridad y
delegan en el primero que ya este cargado. Este despliegue expone varios con
el prefijo `recomendado-` (p.ej. `recomendado-sota`, `recomendado-ha-chatbots`,
`recomendado-stt`) que apuntan a los modelos que el servidor mantiene
calientes habitualmente (`load_policy: pin`/`warm`) — usalos cuando no
necesitas un modelo concreto y prefieres "el mejor disponible ahora mismo"
sin pagar un cold-start. Consulta `GET /v1/models` para ver los disponibles y
sus `routing_targets` actuales. Las cabeceras `X-Ocabra-Router` /
`X-Ocabra-Router-Target` indican a que perfil apuntaste y cual respondio
realmente.

Un router solo elige entre los destinos que saben hacer lo que pide la
peticion. En chat (`/v1/chat/completions`, `/api/chat`, `/api/generate`): si
lleva imagenes, solo destinos con vision; si lleva `tools`, solo con
herramientas; lo mismo con audio y video. Un destino cargado que no sirve no
gana por estar cargado. Si ningun destino del router puede, la respuesta es
400 `model_not_capable`, igual que con un modelo concreto. En `/v1/models` un
router anuncia `vision`, `tools`, `audio_input`, `video_input`,
`image_generation` e `image_editing` si alguno de sus destinos la tiene.
`recomendado-imagen` sirve para los dos endpoints de imagen: genera con un
modelo en `/v1/images/generations` y edita con otro en `/v1/images/edits`.

## Video al estilo OpenAI

`/v1/videos` funciona como la API de video de OpenAI: es **asincrona**.

1. `POST /v1/videos` con `model`, `prompt`, `seconds` y `size` (JSON o
   multipart) devuelve el objeto `video` en `queued`.
2. `GET /v1/videos/{id}` hasta que `status` sea `completed` o `failed`;
   `progress` va de 0 a 100 y `queue_position` dice cuantos tienes delante.
3. `GET /v1/videos/{id}/content` descarga el MP4 (H.264 + AAC: el modelo
   genera tambien el sonido; describelo en el prompt). `?variant=thumbnail`
   da un JPEG del primer fotograma.

**Partir de imagenes.** `input_reference` (como en OpenAI) es el primer
fotograma: el video anima esa imagen siguiendo el prompt. Va como fichero en
multipart, o en JSON como `data:` URL, URL `http(s)` publica o
`{"image_url": ...}`. Sin `size`, el video toma la proporcion de la imagen.
`last_frame` (extension, necesita `input_reference`) es el ultimo fotograma:
el video va de una imagen a la otra. Hasta 20 MB por imagen.

Diferencias: `seconds` es cualquier entero de 1 a 10; `size` se redondea a
multiplos de 64 (`1280x720` sale `1280x704`); `seed`, `negative_prompt` y
`last_frame` son extensiones. Se genera un video a la vez en todo el nodo; uno de 5 s a 720p
tarda ~65 s con el modelo cargado y ~85 s si hay que cargarlo. El fichero se
borra a las 24 h. No disponible en nodos `zero_data`.

## Imagen al estilo OpenAI

Un cliente escrito para la API de imagenes de OpenAI funciona sin cambios
salvo la URL base y la clave:

- `model`: `gpt-image-1`, `gpt-image-1-mini`, `dall-e-3` o `dall-e-2` se
  resuelven al perfil que el administrador haya fijado en el modo
  compatibilidad (normalmente `recomendado-imagen`). Sin `model` se trata
  como `dall-e-2`, igual que OpenAI. Un nombre sin fijar da 404.
- Ediciones: las imagenes pueden ir en `image` o en `image[]` (como las manda
  el SDK); la primera es la base y el resto, referencias. `mask` es opcional.
- `size`: cualquier `AnchoxAlto` (`1024x1024`, `1536x1024`, `1024x1536`...);
  `auto` o un valor no reconocido es 1024x1024.
- `quality`: `low` usa la mitad de pasos de inferencia que el perfil, `high` y
  `hd` la vez y media; `medium`, `standard` y `auto` los del perfil. Si mandas
  `num_inference_steps`, gana ese.
- `response_format`: `url` por defecto con `dall-e-*` (o sin `model`),
  `b64_json` con el resto, como OpenAI. Se acepta siempre el que pidas.
- `background`, `output_format`, `output_compression`, `moderation` y
  `style` se aceptan y se ignoran: la imagen sale siempre en PNG.

## Formatos de audio (TTS)

`mp3` (default), `wav`, `opus`, `flac`, `pcm`, `aac`

## Voces TTS

Dependen del modelo. Usa `GET /v1/audio/voices?model=<profile_id>` para consultar las voces disponibles.

## Carga en frío y estado del modelo

Los modelos se cargan **bajo demanda**. Una petición a un modelo frío mantiene la conexión abierta mientras carga (puede tardar minutos en modelos grandes):

- La respuesta incluye los headers `X-Ocabra-Model-Status`, `X-Ocabra-Model-Id` y, si aún no está cargado, `X-Ocabra-Expected-Wait-Seconds`.
- Durante la carga, el stream SSE emite **comentarios** (`: {...}`) como keepalive y pista de estado. Las líneas SSE que empiezan por `:` son comentarios y las ignora todo parser conforme (el SDK de OpenAI incluido) — **no las parsees como chunks**.
- Para consultar el estado sin lanzar la petición: `GET /v1/models/{id}` → el campo `ocabra` incluye `status`, `loaded` y `expected_wait_seconds`.
- **Sin sitio en la GPU:** `409 insufficient_vram` con `Retry-After`; la memoria se libera cuando otros modelos quedan ociosos.
- **La GPU la retiene una sesión de voz:** `503 gpu_held_by_session` con `Retry-After: 30`, al momento, en vez de intentar una carga que no cabe. El mensaje dice qué modelo retiene la sesión; reintenta cuando acabe. Las líneas de Batches lo reintentan solas.
- **Un modelo recién cargado** no se expulsa hasta que le llegan las peticiones que esperaban su carga.

## Transcripción (STT)

`POST /v1/audio/transcriptions` acepta, además de los campos OpenAI, estos form-params propios de oCabra (**no estándar OpenAI** — un cliente/SDK oficial no los reconoce):

| Campo | Default | Efecto |
|-------|---------|--------|
| `vad_filter` | `true` | Descarta los tramos sin voz (VAD) antes de transcribir (mitiga alucinaciones de Whisper). |
| `condition_on_previous_text` | `false` | Evita que un bucle de repetición se propague vía el contexto del decoder (como WhisperX). |
| `diarize` | `false` | Identificación de hablantes (pyannote); cada segmento de `verbose_json` lleva `speaker`. Soportado por perfiles de los backends `whisper` (faster-whisper, pyannote en el propio proceso) y `whisper_cpp` (vía un sidecar de diarización lanzado de forma perezosa — requiere el backend `whisper` instalado, pyannote vive en su venv). Primera petición paga el coste de carga de pyannote (coste único) y requiere `HF_TOKEN` accesible en el entorno del worker/sidecar. `vibeasr` no implementa diarización: `diarize=true` contra ese perfil responde 400 (`diarization_not_supported`), no se ignora en silencio. |

Límite de subida: 256 MB por parte (configurable). Para audio largo, sube comprimido (`mp3`/`opus`/`flac`) en vez de WAV.

### Transcripción en streaming (baja latencia)

Dos formas de transcribir en vivo:

- **WebSocket transcription-only** (recomendado): `GET /v1/realtime?model=<whisper>&intent=transcription`. Envía audio PCM16 (16 kHz mono) con `input_audio_buffer.append`; el servidor segmenta por VAD y emite:
  - `conversation.item.input_audio_transcription.delta` — hipótesis **parciales** mientras se habla (prefijo estable, LocalAgreement), para baja latencia al primer token.
  - `conversation.item.input_audio_transcription.completed` — transcript **final** del segmento, con extensiones oCabra: `segments` y `words` (timestamps absolutos de sesión) y `speakers` (con perfiles `*-diarized`).

  Configurable por `session.update`: `{ "input_audio_transcription": { "language": "es", "prompt": "...", "diarize": true }, "turn_detection": {...} }`. Con un perfil `*-diarized` (o `diarize:true`) cada segmento lleva `speaker`, y los ids (`speaker_1`, `speaker_2`, …) son **consistentes entre segmentos de la sesión** (emparejamiento por embeddings, no las etiquetas locales de pyannote). Filtra por defecto las alucinaciones de Whisper sobre silencio (rellenos tipo «Gracias/Adiós» que el modelo inventa sobre no-voz), usando el `no_speech_prob` del propio modelo — desactivable con `input_audio_transcription.suppress_hallucinations:false`. Para sesiones largas, pasa `num_speakers` (query o `input_audio_transcription.num_speakers`) con el nº esperado de hablantes — **acota el namespace y evita la deriva de ids**. Para reconexiones, `conversation_id` (query) **reanuda el mismo namespace de hablantes** entre sesiones consecutivas del mismo audio. La sesión sirve `session.created` de inmediato: puedes empezar a enviar audio al momento, y el audio capturado **durante el cold-start del modelo se bufferiza y se transcribe al cargar** (no se pierde). Sin LLM ni TTS. Compatible con clientes de la Realtime Transcription API de OpenAI.
- **Batch sobre modelo caliente**: con el perfil whisper en `load_policy: pin`, `POST /v1/audio/transcriptions` sobre clips de 2–5 s responde en ~200 ms (modelo `base`); sirve para emular streaming con ventanas solapadas.

## Modo agente

Los modelos con id `agent/<slug>` ejecutan un bucle de herramientas en el servidor (servidores MCP y subagentes). Se usan como cualquier modelo en `/v1/chat/completions` (streaming y no-streaming), `/api/chat` (Ollama) y `/v1/realtime` (voz).

- **Cada paso es una petición de chat normal:** preset de contexto, `request_defaults` del perfil, traducción de `reasoning_effort` y reparto por turnos. El modelo base de un agente puede ser un router (`recomendado-*`), que elige destino en cada paso.
- **Streaming real** en todos los pasos: el texto llega token a token también en los intermedios.
- **Tus funciones** (`tools` de la petición) se te devuelven con su nombre y `finish_reason: "tool_calls"`, como con cualquier modelo; las devuelves en mensajes `role: "tool"`.
- **Las herramientas internas** del agente no salen en el stream estándar. Para ver su progreso como eventos SSE de oCabra (`event: ocabra.tool_started` / `ocabra.tool_result`, y sus `tool_calls` en el delta), envía `X-Ocabra-Stream-Events: true`; sin esa cabecera el stream es **OpenAI-estándar**.
- Un error del backend a mitad de un stream llega como chunk `{"error": {...}}` seguido de `[DONE]`.
- **Nivel de razonamiento:** el `reasoning_effort` de tu petición gana; si no mandas ninguno, el del agente (sus `request_defaults`) y luego el del modelo. Un **subagente** piensa por defecto al nivel del agente que le delega (`subagent_reasoning: "inherit"`), o al suyo propio si se configuró con `"own"`. En Realtime, un agente con nivel propio lo usa en vez del `low` de voz, salvo que el cliente pida otro.

## Realtime (voz)

`GET /v1/realtime?model=<modelo|router|agent/slug>` (WebSocket, protocolo de OpenAI Realtime, dialectos beta y GA). La sesión hace STT → LLM → TTS; el STT y el TTS por defecto se configuran en el panel (normalmente los routers `recomendado-stt` / `recomendado-tts`).

- **Arranque:** `session.created` llega al momento, aunque los modelos estén cargando. El audio que mandes mientras tanto se guarda y pasa por el VAD; el turno espera al STT. El estado de cada modelo llega en `session.model_status` (`role`: `stt`/`llm`/`tts`; `status`: `loading`/`ready`/`failed`, con `error`).
- **Turno sin respuesta:** si la transcripción sale vacía (silencio o ruido descartado), llega `conversation.item.input_audio_transcription.completed` con `transcript: ""` e `ignored_reason` (`no_speech`/`hallucination`) y no hay respuesta. Si el STT falla, `conversation.item.input_audio_transcription.failed`. Trata ambos como «turno terminado».
- **Con `server_vad`** el servidor hace el commit y pide la respuesta: no hagas tu propio commit ni `response.create`. Un `response.create` con otra respuesta en curso da el error `conversation_already_has_active_response`; para sustituirla, envía antes `response.cancel`.
- **Idioma:** `input_audio_transcription.language` (beta) o `audio.input.transcription.language` (GA), con un código de idioma (`es`, `en`…), fija el idioma del reconocimiento de voz en cada turno; `prompt`, en el mismo sitio, le da vocabulario o contexto. Sin `language`, Whisper detecta el idioma de cada turno por separado (con frases muy cortas o ruido puede equivocarse). Solo afecta al STT: el LLM responde en el idioma de la conversación o el que pidan las `instructions`, y el idioma de la voz depende del perfil TTS (`voice` / `tts_model`), no de `language`. `session.updated` devuelve el idioma en vigor en `input_audio_transcription.language`.
- **Voz:** `voice` con un nombre de OpenAI usa la voz fijada en la compatibilidad de TTS (por ejemplo `fable`), o elige un perfil TTS directamente con la extensión `tts_model`.
- **Velocidad de la voz:** `speed` (0.25–4.0, 1.0 = normal), el campo de OpenAI: en `session.update` va en `audio.output.speed` (GA) o en la raíz (beta), y en `response.create` para una sola respuesta. Por defecto, el `speed` del perfil de voz (`request_defaults`) y, si no lo tiene, `REALTIME_DEFAULT_TTS_SPEED` (panel). Se aplica también a las frases de espera. `session.updated` devuelve la velocidad en vigor.
- **Razonamiento:** `low` por defecto en voz (`reasoning_effort` en `session.update` o `response.create` para cambiarlo).
- **Mientras espera** (el LLM carga en frío, piensa o procesa un prompt largo, o un agente usa sus herramientas): siempre llega `response.thinking` (`status`: `started`/`done`; `source`: `reasoning`, `waiting` o `tool`). Con `thinking_audio: "on"` además suenan las frases `thinking_phrases`, separadas por `thinking_phrase_interval_s` segundos, con `thinking_sound` de fondo (`music`/`tone`/`none`); durante las herramientas de un agente que ya habló, solo el fondo. Tope: `REALTIME_THINKING_MAX_S` (120 s). Si sonaron, `answer_cue` (`chime`/`none`) marca el inicio de la respuesta. El audio de espera llega como `response.audio.delta` con `filler: true`, y la señal con `answer_cue: true`; nunca en la transcripción. Valores por defecto en el panel; por sesión en `session.update` y por respuesta en `response.create`.
- **Prioridad:** los turnos de voz (y los pasos de su agente) pasan delante de las peticiones normales en la cola de cada modelo, y por defecto se les guarda un hueco al empezar a hablar la persona, para no esperar a que acabe la respuesta larga de otro usuario. Lo que ya genera nunca se interrumpe. Se configura en Ajustes → Prioridades.
- **Música que cuenta el estado** (`thinking_sound: "adaptive"`): la misma música cambia de capas según lo que espera la respuesta: solo colchón al transcribir, bajo si el STT carga, un reloj en cola, bajo y arpegio lento al cargar el LLM, arpegio al leer el prompt, la música completa al razonar y marimba con una herramienta del agente. Cada cambio llega también como evento `response.stage` (`stage`: `transcribing`, `stt_loading`, `queued`, `loading`, `prefill`, `reasoning`, `tool`), útil para un cliente con pantalla. **Acción** si lo activas: en este modo la respuesta se abre al terminar de hablar la persona (`response.created` antes de `…transcription.completed`, como en OpenAI); si el turno sale vacío, se cierra con `response.done` `status: "cancelled"` y `status_details.reason: "turn_ignored"`.
- **Esperas cortas sin sonido** (`thinking_min_wait_s`, 5 s por defecto): si se estima que la respuesta empezará antes (con lo que de verdad tardaron en decir su primera palabra los últimos turnos de voz de ese modelo y nivel de razonamiento, más la carga en frío y la cola), no suena música ni frases (los eventos `response.thinking`/`response.stage` llegan igual). Si la espera sale más larga, o el modelo está cargando o en cola, empiezan igual. `0` = siempre.
- **Frases de estado** (`status_phrases`): `true` usa las del servidor, un objeto `{estado: texto}` las cambia (texto vacío = sin frase) y `false` las apaga. Se dicen una vez al entrar en cada estado; `error` se dice si la respuesta falla.
- **Si la respuesta falla** (el modelo no cabe, error del backend): llega `error` y `response.done` con `status: "failed"`, y con audio suena `error_cue` (`descend`, dos notas descendentes, o `none`).
- **Latencia:** el primer trozo de voz sale en la primera pausa de la respuesta (coma, etc.) sin esperar al punto; el texto sigue llegando mientras suena el audio.
- **Música propia** (`thinking_sound`): además de `music`, `tone`, `adaptive` y `none`, `"file:<nombre>"` suena una pista de la biblioteca en bucle, y `"shuffle"` las mezcla, una distinta en cada espera y sin repetir hasta agotarlas. Las pistas las suben los administradores en Ajustes → General; `GET /ocabra/realtime/music` las lista. Si la pista ya no existe, suena `music`. {{REALTIME_MUSIC_TRACKS}} Con una pista no hay capas por estado, pero `response.stage` y las frases de estado siguen igual.
- **La música baja bajo la frase:** `thinking_duck_db` (−14 por defecto) baja la música mientras suena una frase de espera, en vez de cortarla; `0` no la baja y `"pause"` la para como antes. `thinking_phrase_gain_db` (−6 por defecto) pone las frases de espera y de estado por debajo de la voz de la respuesta. Para el cliente sigue siendo un solo flujo de audio con `filler: true`.
- **Caché de frases:** con `tts_cache: true` la sesión reutiliza el audio de frases cortas que ya dijo («Hecho.», «Voy a pensarlo.») y guarda las nuevas (≤ 6 palabras). Las frases de espera se cachean siempre.

## Caché de audio TTS

`POST /v1/audio/speech` acepta la extensión `"cache": true`: guarda esa síntesis y responde al instante las peticiones idénticas (mismo modelo, voz, texto, formato y parámetros), con la cabecera `X-Ocabra-Tts-Cache: hit|miss`. Pensado para las frases que un cliente dice a menudo. En modo de privacidad normal la caché vive en memoria y en disco, y cada entrada caduca `TTS_CACHE_TTL_HOURS` (7 días por defecto) después de su último uso; en `zero_data`, solo en memoria.
"""


MUSIC_TRACKS_MARK = "{{REALTIME_MUSIC_TRACKS}}"


def _music_tracks_text() -> str:
    """The waiting music tracks on this server right now, for ``/docs``."""
    try:
        from ocabra.core.realtime_music import music_dir

        # Only the file names: opening every WAV header on each /openapi.json
        # (what list_tracks() does) is not needed here.
        directory = music_dir()
        names = (
            sorted((p.stem for p in directory.glob("*.wav")), key=str.lower)
            if directory.is_dir()
            else []
        )
    except Exception:  # noqa: BLE001 - the docs must render without the library
        return ""
    if not names:
        return "Ahora mismo no hay ninguna pista subida en este servidor."
    listed = ", ".join(f"`file:{name}`" for name in names)
    return (
        f"Pistas de este servidor ahora mismo: {listed} "
        "(cambian al subir, renombrar o borrar; la lista al día es `GET /ocabra/realtime/music`)."
    )


def describe(description: str | None) -> str:
    """The API description with the parts that change at runtime filled in."""
    text = description or ""
    if MUSIC_TRACKS_MARK in text:
        text = text.replace(MUSIC_TRACKS_MARK, _music_tracks_text())
    return text


def build_openapi_schema(app: FastAPI) -> dict:
    """Enrich the auto-generated OpenAPI spec with typed request schemas."""
    if app.openapi_schema:
        # The waiting music library changes at runtime (uploads, renames):
        # refresh only the description, the rest of the spec stays cached.
        app.openapi_schema["info"]["description"] = describe(app.description)
        return app.openapi_schema

    from fastapi.openapi.utils import get_openapi

    schema = get_openapi(
        title=app.title,
        version=app.version,
        description=describe(app.description),
        routes=app.routes,
    )

    from ocabra.api.openai._schemas import (
        ChatCompletionRequest,
        ClassifyRequest,
        CompletionRequest,
        EmbeddingRequest,
        ImageGenerationRequest,
        MusicGenerationRequest,
        PoolingRequest,
        RerankRequest,
        ScoreRequest,
        SpeechRequest,
    )
    from ocabra.api.openai.batches import ImageEditsBatchLineBody, TranscriptionBatchLineBody

    # Inject Pydantic schemas into components
    schemas = schema.setdefault("components", {}).setdefault("schemas", {})
    for model_cls in (
        ChatCompletionRequest,
        CompletionRequest,
        EmbeddingRequest,
        SpeechRequest,
        ImageGenerationRequest,
        RerankRequest,
        PoolingRequest,
        ScoreRequest,
        ClassifyRequest,
        MusicGenerationRequest,
        # Not wired to any requestBody below — these describe the shape of
        # a line's "body" inside a Batches JSONL input file, which isn't
        # itself part of any HTTP request schema. Injected here purely so
        # they're discoverable in the Swagger "Schemas" section instead of
        # living only in prose (see POST /v1/batches' description).
        TranscriptionBatchLineBody,
        ImageEditsBatchLineBody,
    ):
        schemas[model_cls.__name__] = model_cls.model_json_schema(
            ref_template="#/components/schemas/{model}"
        )

    # Map endpoints → schemas
    endpoint_schemas = {
        "/v1/chat/completions": "ChatCompletionRequest",
        "/v1/completions": "CompletionRequest",
        "/v1/embeddings": "EmbeddingRequest",
        "/v1/audio/speech": "SpeechRequest",
        "/v1/images/generations": "ImageGenerationRequest",
        "/v1/rerank": "RerankRequest",
        "/v1/pooling": "PoolingRequest",
        "/v1/score": "ScoreRequest",
        "/v1/classify": "ClassifyRequest",
        "/v1/audio/generate": "MusicGenerationRequest",
    }

    for path, schema_name in endpoint_schemas.items():
        if path in schema.get("paths", {}):
            for method_info in schema["paths"][path].values():
                if isinstance(method_info, dict) and "summary" in method_info:
                    method_info["requestBody"] = {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {"$ref": f"#/components/schemas/{schema_name}"}
                            }
                        },
                    }

    # Transcriptions is multipart/form-data (read via request.form), so its
    # fields aren't auto-generated — describe them for the interactive docs.
    tr_methods = schema.get("paths", {}).get("/v1/audio/transcriptions", {})
    for method_info in tr_methods.values():
        if isinstance(method_info, dict) and "summary" in method_info:
            method_info["requestBody"] = {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["file", "model"],
                            "properties": {
                                "file": {"type": "string", "format": "binary", "description": "Audio (wav/mp3/m4a/ogg/flac/webm)."},
                                "model": {"type": "string", "description": "Whisper profile_id."},
                                "language": {"type": "string"},
                                "prompt": {"type": "string"},
                                "response_format": {"type": "string", "enum": ["json", "text", "srt", "vtt", "verbose_json"], "default": "json"},
                                "temperature": {"type": "number", "default": 0.0},
                                "timestamp_granularities[]": {"type": "array", "items": {"type": "string", "enum": ["segment", "word"]}},
                                "diarize": {"type": "boolean", "description": "Identificación de hablantes (pyannote, extensión oCabra). Soportado por whisper (en proceso) y whisper_cpp (sidecar lazy, requiere el backend whisper instalado). Carga pyannote de forma perezosa en la primera petición. Contra vibeasr responde 400."},
                                "vad_filter": {"type": "boolean", "default": True, "description": "Descarta tramos sin voz (VAD) antes de transcribir."},
                                "condition_on_previous_text": {"type": "boolean", "default": False, "description": "Evita que un bucle de alucinación se propague vía el contexto del decoder."},
                            },
                        }
                    }
                },
            }

    # Same reasoning as transcriptions above: /v1/images/edits is
    # multipart/form-data (read via request.form), not auto-generated.
    edit_methods = schema.get("paths", {}).get("/v1/images/edits", {})
    for method_info in edit_methods.values():
        if isinstance(method_info, dict) and "summary" in method_info:
            method_info["requestBody"] = {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["prompt"],
                            "properties": {
                                "image": {"type": "string", "format": "binary", "description": "Imagen base PNG a editar. Obligatoria, aquí o en image[]."},
                                "image[]": {"type": "array", "items": {"type": "string", "format": "binary"}, "description": "Como la manda el SDK de OpenAI: una o varias imágenes; la primera es la base y el resto, referencias."},
                                "mask": {"type": "string", "format": "binary", "description": "PNG opcional; pixeles transparentes marcan el area a repintar. Sin mask, edicion img2img sobre la imagen completa."},
                                "image_ref_1": {"type": "string", "format": "binary", "description": "Imagen de referencia extra opcional (pipelines multi-imagen, hasta 3)."},
                                "image_ref_2": {"type": "string", "format": "binary"},
                                "image_ref_3": {"type": "string", "format": "binary"},
                                "model": {"type": "string", "description": "Profile ID, router (recomendado-imagen) o nombre de OpenAI fijado en el modo compatibilidad (gpt-image-1, dall-e-2...)."},
                                "quality": {"type": "string", "enum": ["low", "medium", "high", "auto", "standard", "hd"], "description": "Se traduce a pasos de inferencia sobre los del perfil: low x0,5, high/hd x1,5. Si mandas num_inference_steps, gana ese."},
                                "prompt": {"type": "string", "description": "Descripcion de la edicion."},
                                "response_format": {"type": "string", "enum": ["b64_json", "url"], "description": "Por defecto b64_json; url si el modelo pedido es dall-e-* o no se manda, como OpenAI."},
                                "n": {"type": "integer", "default": 1},
                                "size": {"type": "string"},
                                "negative_prompt": {"type": "string"},
                                "num_inference_steps": {"type": "integer"},
                                "guidance_scale": {"type": "number"},
                                "strength": {"type": "number"},
                                "seed": {"type": "integer"},
                                "user": {"type": "string"},
                            },
                        }
                    }
                },
            }

    # Add WebSocket endpoints (Swagger can't auto-generate these)
    paths = schema.setdefault("paths", {})
    paths["/v1/realtime"] = {
        "get": {
            "tags": ["OpenAI Realtime"],
            "summary": "Realtime audio session (WebSocket)",
            "description": (
                "**WebSocket** endpoint for bidirectional audio streaming.\n\n"
                "Establishes a session that coordinates STT → LLM → TTS in real-time.\n\n"
                "### Connection\n"
                "```\n"
                "ws://<host>/v1/realtime?model=<profile_id>\n"
                "Authorization: Bearer <api_key>\n"
                "```\n\n"
                "### Client → Server events\n"
                "| Event | Descripcion |\n"
                "|-------|-------------|\n"
                "| `session.update` | Configurar sesion (modalities, voice, instructions, "
                "turn_detection, input_audio_format, output_audio_format, tools; extensiones "
                "de oCabra: `tts_model`, `reasoning_effort`, `reasoning_budget`, "
                "`input_audio_routing`, `thinking_audio`, `thinking_phrases`, "
                "`thinking_phrase_interval_s`, `thinking_sound`, `answer_cue`, "
                "`tts_cache`; y `speed`, en la raíz o en `audio.output`) |\n"
                "| `input_audio_buffer.append` | Enviar chunk de audio PCM16 (base64) |\n"
                "| `input_audio_buffer.commit` | Forzar procesamiento del buffer |\n"
                "| `input_audio_buffer.clear` | Limpiar buffer de audio |\n"
                "| `response.create` | Solicitar respuesta del LLM (`response` puede cambiar "
                "para esa respuesta tools, temperature, reasoning y los sonidos de espera). "
                "Con otra respuesta en curso: error `conversation_already_has_active_response` |\n"
                "| `response.cancel` | Cancelar respuesta en curso |\n"
                "| `conversation.item.create` | Añadir un mensaje o un `function_call_output` |\n\n"
                "### Server → Client events\n"
                "| Event | Descripcion |\n"
                "|-------|-------------|\n"
                "| `session.created` | Sesion iniciada, al momento aunque los modelos carguen |\n"
                "| `session.updated` | Config de sesion actualizada |\n"
                "| `session.model_status` | (oCabra) `role` stt/llm/tts, `model`, `status` "
                "loading/ready/failed, `error` |\n"
                "| `session.loading` | (oCabra) un turno espera a que cargue un modelo |\n"
                "| `input_audio_buffer.speech_started` | VAD detecto inicio de habla |\n"
                "| `input_audio_buffer.speech_stopped` | VAD detecto fin de habla |\n"
                "| `input_audio_buffer.committed` | Buffer procesado |\n"
                "| `conversation.item.created` | Nuevo item en conversacion |\n"
                "| `conversation.item.input_audio_transcription.completed` | Transcripcion del "
                "usuario; vacia con `ignored_reason` (no_speech/hallucination) = turno sin "
                "respuesta |\n"
                "| `conversation.item.input_audio_transcription.failed` | El STT fallo |\n"
                "| `response.thinking` | (oCabra) espera antes de las palabras: `status` "
                "started/done, `source` reasoning/waiting/tool |\n"
                "| `response.created` | Respuesta iniciada |\n"
                "| `response.audio.delta` | Chunk de audio TTS (base64); `filler: true` = sonido "
                "de espera, `answer_cue: true` = señal de inicio de respuesta |\n"
                "| `response.function_call_arguments.delta` / `.done` | Llamada a una funcion "
                "de la sesion |\n"
                "| `response.audio.done` | Audio TTS completado |\n"
                "| `response.audio_transcript.delta` | Texto parcial de la respuesta |\n"
                "| `response.audio_transcript.done` | Texto completo de la respuesta |\n"
                "| `response.done` | Respuesta completada |\n"
                "| `error` | Error en la sesion |\n\n"
                "### Dialectos\n"
                "Acepta el `session.update` **beta** (`input_audio_format`, `voice`, "
                "`input_audio_transcription`, `turn_detection` en la raiz) y el **GA** "
                "(`session.type: \"realtime\"`, `session.audio.input.{format,transcription,"
                "turn_detection}`, `session.audio.output.{format,voice}`, `output_modalities`). "
                "Con GA, `session.updated` devuelve tambien la forma GA y los eventos de audio "
                "usan los nombres GA (`response.output_audio.delta`, "
                "`response.output_audio_transcript.delta`...).\n\n"
                "### Audio formats\n"
                "- Input: PCM16 mono little-endian, G.711 u-law o A-law. La frecuencia es la "
                "declarada: GA `{\"type\":\"audio/pcm\",\"rate\":24000}` (24 kHz si no se "
                "indica), `audio/pcmu`/`audio/pcma` (8 kHz); beta `pcm16` = **16 kHz** salvo "
                "`input_audio_sample_rate`, `g711_ulaw`/`g711_alaw` = 8 kHz. Se remuestrea a 16 kHz "
                "para VAD y STT; tiempos y offsets son de audio real.\n"
                "- Output: PCM16 a 24 kHz por defecto, o el formato/frecuencia pedidos "
                "(`audio/pcmu` para telefonia).\n"
                "- `voice`: un nombre de OpenAI (`alloy`, `echo`...) usa la voz fijada para el "
                "en la compatibilidad de TTS.\n"
                "- `turn_detection.threshold` en la escala de OpenAI (0-1, 0,5 por defecto); "
                "`create_response:false` confirma el turno sin contestar; "
                "`interrupt_response:false` desactiva el corte de la respuesta cuando el "
                "usuario habla.\n"
            ),
            "parameters": [
                {
                    "name": "model",
                    "in": "query",
                    "required": True,
                    "description": "LLM de la sesion: profile_id, router (`recomendado-*`) "
                    "o agente (`agent/<slug>`); con `intent=transcription`, el modelo STT",
                    "schema": {"type": "string", "example": "qwen3-8b"},
                }
            ],
            "responses": {
                "101": {"description": "WebSocket upgrade exitoso"},
                "1008": {"description": "Autenticacion requerida (WebSocket close)"},
            },
        }
    }

    app.openapi_schema = schema
    return schema
