# oCabra — Arquitectura y estado

## Concepto

Servidor de modelos de IA de alto rendimiento compatible con las APIs de OpenAI y Ollama.
Gestiona múltiples GPUs, carga modelos bajo demanda, y sirve cualquier tipo de modelo
(LLM, imagen, audio, TTS, multimodal). Incluye sistema de autenticación propio (JWT + API keys),
grupos de acceso a modelos, y gateway para servicios interactivos de generación.

---

## Hardware objetivo

| GPU | VRAM | TDP |
|-----|------|-----|
| RTX 3060 (GPU 0) | 12 GB | 170 W |
| RTX 3090 (GPU 1) | 24 GB | 370 W |

---

## Stack tecnológico

| Capa | Tecnología |
|------|-----------|
| Backend API | Python 3.11, FastAPI, Pydantic v2 |
| ORM / DB | SQLAlchemy 2.0 async, Alembic, PostgreSQL |
| Cache / Queue | Redis |
| GPU monitoring | pynvml (NVML bindings) |
| Backend LLM | vLLM + llama.cpp + SGLang (+ TensorRT-LLM opcional) |
| Backend Imagen | Diffusers + Accelerate |
| Backend Audio | faster-whisper |
| Backend TTS | Transformers (Qwen3-TTS, Kokoro), Chatterbox (Resemble AI) |
| Frontend | React 18 + TypeScript + Vite + TailwindCSS + Radix UI |
| Charts | Recharts |
| Estado frontend | Zustand |
| Tiempo real | WebSockets + SSE (FastAPI nativo) |
| Contenedores | Docker Compose con perfiles |
| Frontend serve | Nginx |
| Reverse proxy | Caddy |

## Estado actual

Fases 0–8 y bloques 1–26 entregados (historia en `docs/archive/ROADMAP-hasta-2026-12.md`;
las fases originales en `docs/archive/PLAN-fases-de-implementacion.md`).
El trabajo pendiente vive en `docs/tareas/`, una línea de trabajo por fichero.

### Implementado en código

- Fases 0–5 completas.
- IDs canónicas de modelo `backend/model`, con alias `backend_model_id` en OpenAI `/v1/*`.
- Backends first-class: `vllm`, `diffusers`, `whisper`, `tts`, `voxtral`, `ollama`, `llama_cpp`, `sglang`, `tensorrt_llm`, `bitnet`, `acestep`.
- **Auth system completo**: JWT (cookie HTTP-only), API keys por usuario (`sk-ocabra-...`), 3 roles (`user`, `model_manager`, `system_admin`), grupos de acceso a modelos con `group_id` en API keys y request stats.
- Modo sin key configurable por separado para OpenAI y Ollama (anonymous → solo grupo default).
- **Settings persistidos en BD** (`server_config`): `PATCH /ocabra/config` persiste en PostgreSQL; `.env` solo establece valores iniciales.
- **Gateway de servicios** (`gateway/`): proxy para HunyuanVideo, ComfyUI, A1111, AceStep con directorio autenticado.
- **Stats ampliadas**: endpoints `recent`, `by-user`, `by-group`, `my`, `my-group`; admin puede crear keys para otros usuarios.
- ~~**Langfuse**: Integración de observabilidad LLM opcional (desactivada por defecto).~~ Retirada en 2026-11.
- **Voice Pipeline completo**:
  - TTS con encoding real (MP3/WAV/PCM/FLAC) y streaming por frases
  - Voxtral TTS backend (vllm-omni)
  - OpenAI Realtime API WebSocket (`/v1/realtime`) con pipeline STT→LLM→TTS y VAD
- **WebSocket system_alert**: alertas de temperatura GPU y fallos de carga de modelos.
- UI Settings y Stats con tabs (Radix); dashboard con log de últimas peticiones.
- Configuración por modelo con estimación rápida de memoria y probe real de engine vLLM.
- Endpoints expuestos: `/ocabra/models/storage`, `/metrics`, `/health`, `/ready`, `/ocabra/services/*`, `/ocabra/host/stats`.
- Stats persistidos: `request_stats`, `gpu_stats`, `model_load_stats`.
- Compilación de engines TRT-LLM desde la UI: `CompileManager`, endpoints SSE, modal y página `TrtllmEngines`.
- Path traversal protegido con `_is_path_within_base()` en borrado de modelos y engines.
- `global_schedules` persistido en BD via `replace_global_schedules()`.
- `last_request_at` persistido en Redis; rehidratado al arrancar.
- CORS restringido a `localhost/127.0.0.1` via `allow_origin_regex`.
- Frontend servido por Nginx; Caddy como reverse proxy.
- **Model Profiles (Fase 6)**: Separación modelos/perfiles. `ModelProfile` con CRUD, resolución por `profile_id`, fallback legacy, worker sharing por `(base_model_id, load_overrides_hash)`, assets de perfil, UI en Models.
- **Chatterbox TTS (Fase 7 parcial)**: Backend first-class para Chatterbox Multilingual (23 idiomas, voice cloning). Worker FastAPI, validación de `voice_ref`, detección en scanner/registry.
- **Resiliencia de backends (Bloque 11)**: Interfaz unificada multi-modal (`ModalityType`, `supported_modalities()`), evicción LRU + umbral VRAM, busy timeout con `ActiveRequest` tracking, `BackendProcessManager` con health checks y auto-restart.
- **Federación P2P (Bloque 12)**: Modo federado peer-to-peer completo. `FederationManager` con heartbeat, cifrado Fernet, proxy transparente, load balancing, inventario federado en `/v1/models` y `/api/tags`, UI de gestión de peers, operaciones remotas.
- **Observabilidad de potencia + stats ampliadas (Bloque 13)**: Contenedor `hw-monitor` (RAPL CPU + NVML GPU → Redis + tabla `server_stats` vía migración `0015`). `cost_calculator.py` y endpoints `/ocabra/stats/by-api-key`, `/server-power`, `/federation`, detalle por usuario. Paneles frontend: `ApiKeyPanel`, `CostSavingsCard`, `FederationPanel`, `UserDetailPanel`, `EnergyPanel` rediseñado, layout renovado. Benchmark harness de motores y runner manual de datasets externos por aplicación en `benchmark/`; contrato y uso en `docs/BENCHMARKS.md`.
- **OpenAI Batches + Files API + ACL de modelos (Bloque 14)**: Files API (`/v1/files` — upload/retrieve/delete/content) y Batches API (`/v1/batches` — create/retrieve/list/cancel) con migración `0016`. `BatchProcessor` en background despacha in-process vía `ASGITransport` impersonando al owner con `X-Gateway-Token` + `X-Internal-User-Id`. Endpoints soportados dentro de batches: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/speech` (TTS; respuesta binaria guardada como fichero `batch_artifact` aparte, no inline), `/v1/audio/transcriptions` (extensión propia no-estándar: la línea referencia un `file_id` con `purpose="batch_input_audio"` en vez de llevar el audio inline). `/v1/images/edits` no es viable — requiere subir un binario en la petición sin que exista todavía una extensión equivalente. `/ocabra/models` ahora filtra por `accessible_model_ids` para no-admin (igual que `/v1/models`).
- **Tests**: 586+ tests cubriendo path traversal, config, model manager, worker lifecycle, Langfuse, profiles, modalities, eviction, busy timeout, process manager, y federación (54 tests).
- **Backends ternarios recientes**: Bonsai 27B mediante el fork PrismML del
  backend BitNet y VibeASR como backend STT CPU-first, con planificación y
  resolución de artefactos endurecidas en el Bloque 18.
- **Fiabilidad de peticiones (Bloque 18)**: Realtime STT participa en el ciclo
  de actividad, las peticiones esperan transiciones `UNLOADING`, los IDs
  canónicos resuelven perfiles habilitados y stats conserva errores/backend.
- **Observabilidad Realtime (Bloque 19)**: el WebSocket conserva la identidad
  autenticada y registra sesión, STT, chat y TTS en `request_stats` y logs
  estructurados, sin persistir audio, conversación ni credenciales.

### Validaciones end-to-end confirmadas

- `llama.cpp`: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` — registro, load, chat correctos.
- `SGLang`: `HuggingFaceTB/SmolLM2-135M-Instruct` — health/load correctos.
- `TensorRT-LLM`: `tensorrt_llm/Qwen3-8B-fp16` — carga, respuesta, descarga sin huérfanos.
- `vLLM`: `vllm/Qwen/Qwen3.5-0.8B` y `vllm/Qwen/Qwen3-32B-AWQ` (con `max_model_len=7800`).
- Compatibilidad Ollama: `/api/chat`, `/api/generate`, `/api/embed` (con fallback a `/api/embeddings` para Ollama < 0.3).
- Tests backend en verde: `test_service_manager.py`, `test_llama_cpp_backend.py`, `test_sglang_backend.py`, `test_tensorrt_llm_backend.py`, `test_path_traversal.py`, `test_config_patch.py`, `test_model_manager_config.py`, `test_worker_lifecycle.py`, `test_langfuse_tracer.py`.

### Referencia operativa

- Benchmark baseline: `docs/benchmarks/qwen3-backends-2026-04-03.md` (`vllm`, `tensorrt_llm`, `ollama` sobre Qwen3).
- Benchmarks puntuales por aplicación: `docs/BENCHMARKS.md`; primer adaptador para las suites LLM, STT, diarización y embeddings de Escriba.

---

## Arquitectura

```
                    ┌─────────────────────┐
                    │   oCabra Core API   │  FastAPI
                    │  ┌───────────────┐  │
                    │  │ OpenAI compat │  │  /v1/*
                    │  │ Ollama compat │  │  /api/*
                    │  │ oCabra admin  │  │  /ocabra/*
                    │  └───────┬───────┘  │
                    │  ┌───────▼───────┐  │
                    │  │  GPU Manager  │  │  pynvml, scheduling
                    │  │ Model Manager │  │  load/unload/pin
                    │  │ Worker Pool   │  │  process lifecycle
                    │  └───────┬───────┘  │
                    └─────────┼───────────┘
                              │
          ┌───────────────────┼──────────────────────┐
          │                   │                      │
   ┌──────▼──────┐   ┌────────▼───────┐   ┌─────────▼──────┐
   │ vLLM worker │   │Diffusers worker│   │ Whisper/TTS    │
   │ (por modelo)│   │ (por modelo)   │   │ worker         │
   │ GPU 0 o 1   │   │ GPU 0 o 1      │   │ GPU 0 o 1      │
   └─────────────┘   └────────────────┘   └────────────────┘

   Redis: event bus, queues, cache de metadatos
   PostgreSQL: config, stats, model registry
   Web UI: React SPA (Nginx), WebSocket → Core API
```

### Ciclo de vida de un modelo

```
DISCOVERED → CONFIGURED → [LOADING] → LOADED → [IDLE] → [UNLOADING] → UNLOADED
                               ↑                    │
                               └────────────────────┘  (reload bajo demanda / pin)
```

---

## Estructura de directorios

```
ocabra/
├── docker-compose.yml
├── .env.example
├── docs/
│   └── PLAN.md
│
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── alembic/
│   └── ocabra/
│       ├── main.py                  # FastAPI app, lifespan
│       ├── config.py                # Settings (pydantic-settings, .env)
│       ├── database.py              # SQLAlchemy async engine + session
│       ├── redis_client.py
│       │
│       ├── api/
│       │   ├── openai/              # /v1/* endpoints
│       │   │   ├── models.py
│       │   │   ├── chat.py
│       │   │   ├── completions.py
│       │   │   ├── embeddings.py
│       │   │   ├── images.py
│       │   │   ├── audio.py
│       │   │   └── pooling.py
│       │   ├── ollama/              # /api/* endpoints
│       │   │   ├── tags.py
│       │   │   ├── show.py
│       │   │   ├── pull.py
│       │   │   ├── generate.py
│       │   │   ├── chat.py
│       │   │   ├── embeddings.py
│       │   │   └── delete.py
│       │   └── internal/            # /ocabra/* endpoints
│       │       ├── models.py
│       │       ├── gpus.py
│       │       ├── stats.py
│       │       ├── config.py
│       │       ├── downloads.py
│       │       ├── registry.py
│       │       ├── services.py
│       │       ├── trtllm.py
│       │       └── ws.py
│       │
│       ├── core/
│       │   ├── gpu_manager.py       # Detección, monitoreo NVML, power stats
│       │   ├── model_manager.py     # Load/unload/pin, state machine
│       │   ├── scheduler.py         # GPU assignment, pressure eviction, schedules
│       │   ├── worker_pool.py       # Spawn/kill/proxy a workers
│       │   ├── model_ref.py         # IDs canónicas backend/model
│       │   ├── service_manager.py   # Orquestación de servicios interactivos
│       │   └── trtllm_compile_manager.py
│       │
│       ├── backends/
│       │   ├── base.py              # BackendInterface abstracta
│       │   ├── vllm_backend.py      # vLLM process manager + proxy
│       │   ├── diffusers_backend.py # Stable Diffusion / FLUX
│       │   ├── whisper_backend.py   # faster-whisper
│       │   ├── tts_backend.py       # Qwen3-TTS, Kokoro
│       │   ├── ollama_backend.py
│       │   ├── bitnet_backend.py
│       │   ├── acestep_backend.py
│       │   └── vllm_recipes.py
│       │
│       ├── registry/
│       │   ├── huggingface.py       # HF Hub API: buscar, metadata, download
│       │   ├── ollama_registry.py   # ollama.com model list
│       │   ├── bitnet_registry.py
│       │   └── local_scanner.py     # Escanear modelos locales
│       │
│       ├── stats/
│       │   ├── collector.py         # Middleware de métricas por request
│       │   ├── gpu_power.py         # Energía, estimación coste por petición
│       │   └── aggregator.py        # Agregación periódica a BD
│       │
│       └── db/
│           ├── model_config.py      # SQLAlchemy: ModelConfig, EvictionSchedule
│           ├── stats.py             # SQLAlchemy: RequestStat, GpuStat, ModelLoadStat
│           └── trtllm.py            # SQLAlchemy: metadatos de compilación TRT-LLM
│
├── frontend/
│   ├── Dockerfile
│   ├── nginx.conf
│   ├── package.json
│   ├── vite.config.ts
│   └── src/
│       ├── App.tsx
│       ├── pages/
│       │   ├── Dashboard.tsx        # GPU cards, modelos activos, logs live
│       │   ├── Models.tsx           # Modelos instalados + acciones
│       │   ├── Explore.tsx          # Browser HuggingFace + Ollama
│       │   ├── Playground.tsx       # Chat/imagen/audio de prueba
│       │   ├── Stats.tsx            # Gráficos de uso, tokens, energía
│       │   ├── Settings.tsx         # Config servidor, GPUs, storage, schedules
│       │   └── TrtllmEngines.tsx    # Engines TRT-LLM compilados
│       ├── components/
│       │   ├── gpu/
│       │   │   ├── GpuCard.tsx
│       │   │   └── PowerGauge.tsx
│       │   ├── models/
│       │   │   ├── ModelCard.tsx
│       │   │   ├── ModelBadges.tsx   # Capabilities badges
│       │   │   └── DownloadQueue.tsx
│       │   ├── playground/
│       │   │   ├── ChatInterface.tsx
│       │   │   ├── ImageInterface.tsx
│       │   │   └── AudioInterface.tsx
│       │   └── common/              # Componentes base propios (Radix UI debajo)
│       ├── api/
│       │   └── client.ts            # Typed API client (oCabra internal API)
│       ├── stores/
│       │   ├── gpuStore.ts
│       │   ├── modelStore.ts
│       │   ├── downloadStore.ts
│       │   └── serviceStore.ts
│       └── hooks/
│           └── useWebSocket.ts
│
└── workers/                         # Scripts standalone para backends
    ├── diffusers_worker.py
    ├── llama_cpp_worker.py
    ├── sglang_worker.py
    ├── tensorrt_llm_worker.py
    ├── tts_worker.py
    ├── vllm_worker.py               # Wraps vLLM OpenAI server + healthcheck
    └── whisper_worker.py
```

---

## Capacidades reportadas por la API

Cada modelo expone sus capacidades en `/v1/models` y `/api/show`:


**Convención de IDs (post Fase 6):**
- `model_id` (interno): formato `backend/model` (ej: `vllm/Qwen/Qwen3-8B`). Solo visible para admins en `/ocabra/models`.
- `profile_id` (público): nombre corto sin `/` (ej: `chat`, `tts-glados`, `stt-diarized`). Es lo que los clientes usan en `/v1/*`.
- **`/v1/models` solo lista perfiles habilitados.** Un modelo sin perfiles no es accesible via API.
- **Pre-Fase 6 (actual):** `model_id` canónico y `backend_model_id` alias se aceptan directamente en `/v1/*`.

```json
// Pre-Fase 6 (actual): expone model_id canónico
{
  "id": "vllm/mistral-7b-instruct",
  "capabilities": {
    "chat": true, "completion": true, "tools": true, "vision": false,
    "embeddings": false, "reasoning": false, "streaming": true,
    "context_length": 32768
  },
  "status": "loaded",
  "ocabra": {
    "load_policy": "warm",
    "gpu": [1],
    "vram_used_mb": 8200,
    "display_name": "mistral-7b-instruct",
    "backend_model_id": "mistral-7b-instruct"
  }
}

// Post-Fase 6: expone profile_id (el modelo base es interno)
{
  "id": "chat",
  "object": "model",
  "owned_by": "ocabra",
  "ocabra": {
    "category": "llm",
    "status": "loaded",
    "capabilities": { "chat": true, "tools": true, "streaming": true, "context_length": 8192 },
    "display_name": "Chat (Qwen3-8B)"
  }
}
```

---

## Políticas de carga de modelos

| Política | Carga | Descarga por idle | Descarga por presión | Schedule de evicción | Recarga automática |
|---|---|---|---|---|---|
| **`pin`** | Al arrancar oCabra | Nunca | Solo último recurso | Sí (se descarga en ventana horaria) | Sí, al terminar la ventana o cuando haya VRAM |
| **`warm`** | Primera petición | No | Sí (prioridad baja) | Sí (se descarga en ventana horaria) | Sí, en cuanto haya VRAM y fuera de ventana |
| **`on_demand`** | Primera petición | Sí (tras idle timeout) | Sí (primera en salir) | No aplica (ya se descarga sola) | No (se carga al llegar petición) |

**Orden de evicción** bajo presión (primero en salir):
1. `on_demand` con mayor idle time
2. `on_demand` recientes
3. `warm`
4. `pin` (solo si no queda otra opción)

**Schedules de evicción** (ventanas horarias configurables por modelo o globalmente):
- Durante la ventana: se descargan modelos `warm` y/o `pin` para liberar VRAM/energía.
- Al salir de la ventana: los modelos `pin` y `warm` con `auto_reload=true` se recargan.
- Múltiples schedules posibles (e.g., "lun-vie 02:00-06:00", "fines de semana todo el día").

## GPU Scheduler — Asignación

1. **Preferred GPU** configurado por servidor (default: GPU1 = 3090) y override por modelo.
2. **Fit check**: si el modelo no cabe en la GPU preferida, se intenta la alternativa.
3. **Tensor parallelism**: si el modelo no cabe en ninguna GPU individual, se usa span GPU0+GPU1.

---

## Estadísticas de energía

Por cada request se registra:
- Duración (ms)
- Tokens de entrada / salida
- GPU utilizada
- Δ energía estimada (W·s) = `power_draw_avg × duration_s`
- Coste energético estimado (configurable €/kWh)

Reportado en `/ocabra/stats/energy` y visible en la UI.

---

## Integración LiteLLM (retirada)

La sincronización con LiteLLM Proxy se retiró en noviembre de 2026: oCabra usa su
propia autenticación (JWT + API keys) y ya no publica su lista de modelos en LiteLLM.

---

---

## Docker Compose — Servicios

```yaml
services:
  api:          # oCabra Core API (FastAPI) — GPU passthrough nvidia
  frontend:     # React SPA servida por Nginx
  postgres:     # PostgreSQL 16
  redis:        # Redis 7
  caddy:        # Reverse proxy: / → frontend, /v1 /api /ocabra → api
```

Workers de modelos son subprocesos gestionados por `api`, NO servicios Docker separados
(para poder asignar GPU dinámicamente y controlar el ciclo de vida).

---
