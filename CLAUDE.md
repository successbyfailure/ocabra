# CLAUDE.md — Instrucciones para agentes Claude Code

Este fichero es leído automáticamente por Claude Code al abrir el proyecto.

## Proyecto: oCabra

Servidor de modelos de IA multi-GPU compatible con APIs OpenAI y Ollama.
`docs/tareas/` (una línea de trabajo por fichero, se edita con
`python3 .fulcrum/bin/tareas`) es la fuente de verdad del trabajo pendiente; `AGENTS.md`
resume las reglas de trabajo comunes a cualquier agente.

## Stack rápido

| Capa | Tecnología |
|------|-----------|
| Backend | Python 3.11, FastAPI, SQLAlchemy 2.0 async, Pydantic v2 |
| DB | PostgreSQL 16 + Alembic (migraciones) |
| Cache | Redis 7 |
| GPU | pynvml |
| Backends IA | llama.cpp (upstream y fork `llamacpp_mks`), Ollama, vLLM, SGLang, Diffusers, faster-whisper, whisper.cpp, TTS varios… (`backend/ocabra/backends/`), instalables en caliente vía OCI |
| Frontend | React 18 + TypeScript + Vite + TailwindCSS + Radix UI + Zustand |
| Deploy | Docker Compose + Caddy |

## Comandos clave

```bash
# Levantar el stack completo
docker compose up -d

# Solo desarrollo backend (fuera de Docker)
cd backend && python -m uvicorn ocabra.main:app --reload --port 8000

# Migraciones
cd backend && alembic upgrade head
cd backend && alembic revision --autogenerate -m "descripcion"

# Frontend dev
cd frontend && npm run dev

# Tests backend (con y sin Postgres: sin DATABASE_URL se saltan los requires_db)
cd backend && pytest
cd backend && env -u DATABASE_URL .venv/bin/python -m pytest -q

# Tests frontend
cd frontend && npm test

# Linting / formato
cd backend && ruff check . && ruff format .
cd frontend && npm run lint
```

## Versionado

El número de versión vive en **dos** sitios y **deben coincidir siempre**:

- `backend/ocabra/config.py` → la constante `APP_VERSION` (se expone en `/health`
  y en `app.version`). **No se puede sobreescribir desde `.env`**: antes había un
  `APP_VERSION` en `.env` que pisaba el código y dejaba nodos sirviendo un número
  viejo (mapache, con código 0.82, decía 0.74.0); ahora un validador lo ignora.
  No lo vuelvas a añadir al `.env`.
- `frontend/package.json` → `"version"` — el footer del sidebar (`src/components/layout/Sidebar.tsx`) lo lee en build-time vía `__APP_VERSION__` (inyectado por `vite.config.ts`), así que basta con subir `package.json`; no hay un tercer sitio que tocar a mano (antes era un string `"v0.5.0"` hardcodeado y por eso se desincronizaba).

`backend/pyproject.toml` lleva `0.0.0` a propósito y no es la versión de la
app: no lo subas.

Tras cualquier cambio con entidad (feature, fix no trivial, cambio de
comportamiento visible), sube **los dos** a la vez, al mismo valor, y
regenera el lockfile para que no quede desincronizado: `cd frontend && npm
install --package-lock-only`. Sigue semver (`MAJOR.MINOR.PATCH`): `PATCH`
para fixes aislados, `MINOR` para features/cambios de comportamiento,
`MAJOR` solo si el usuario lo pide explícitamente. Cambios triviales
(typos, comentarios, refactor sin efecto observable) no requieren bump.

Si el cambio que motiva el bump lo puede notar alguien que use la API, anota
también la entrada en el changelog que sirve el servidor (ver la sección
siguiente). Hay un test que falla si subes de versión sin hacerlo.

## Publicar una versión (y cómo se actualizan los nodos)

Una versión publicada es una **etiqueta git `vX.Y.Z`** igual a `APP_VERSION` y
a `frontend/package.json`, más las imágenes
`ghcr.io/successbyfailure/ocabra-{api,frontend,node}:X.Y.Z` (y `latest`) y la
release de GitHub con la sección del changelog. Sin minutos de Actions se
publica **a mano desde el hub** (los workflows `release.yml` y
`backends-native.yml` quedan solo con lanzamiento manual):

```bash
git tag v0.98.0 && git push origin v0.98.0
backend/scripts/publish-release.sh 0.98.0            # --no-node: sin la imagen CUDA del nodo
```

El script construye desde un worktree limpio de la etiqueta (nunca el árbol de
trabajo, que puede tener WIP de otras sesiones) y sube con `gh auth token`.

No etiquetes sin que el usuario lo pida: publicar una etiqueta es lo que hace
que los nodos con política `auto` se actualicen solos.

Cómo se actualiza cada tipo de nodo (`backend/ocabra/core/self_update.py`):

- **Stack compose con imágenes de GHCR** (`OCABRA_API_IMAGE` y
  `OCABRA_FRONTEND_IMAGE` en `.env` apuntando a
  `ghcr.io/successbyfailure/ocabra-*:X.Y.Z`): se actualiza solo según su
  política (Ajustes → General → Actualizaciones). El actualizador es un
  contenedor de un solo uso (`ocabra-updater`) que hace `git merge --ff-only`
  hasta la etiqueta, cambia esas dos líneas del `.env`, `pull` + `up -d` de api
  y frontend, y vuelve atrás si `/health` no da la versión nueva. Si la copia
  de git tiene cambios locales, no avanza y no toca nada.
- **Stack que compila sus imágenes** (el hub, sin esas variables): solo avisa;
  se sigue desplegando como hasta ahora (build desde un worktree limpio).
- **Imagen `ocabra-node`** (pods): no se actualiza desde dentro.
- Para pasar un nodo a imágenes publicadas: añade al `.env`
  `OCABRA_API_IMAGE=ghcr.io/successbyfailure/ocabra-api:X.Y.Z` y
  `OCABRA_FRONTEND_IMAGE=ghcr.io/successbyfailure/ocabra-frontend:X.Y.Z` y haz
  `docker compose pull api frontend && docker compose up -d api frontend`.

Los backends nativos se publican con
`GHCR_TOKEN=$(gh auth token) backend/scripts/publish-native-backends.sh [backend…]`
(o el workflow `backends-native.yml` cuando haya minutos); los Python pesados (vLLM, torch…)
se siguen publicando desde el hub copiando la instalación de producción
(`python -m ocabra.core.oci_registry publish`).

## Documentación que sirve el propio servidor

Además del Swagger en `/docs`, oCabra publica dos páginas en prosa dirigidas a
**quien construye aplicaciones y agentes contra la API**, no a quien desarrolla
oCabra:

| Ruta | Contenido | Fuente |
|------|-----------|--------|
| `/docs/changelog` | Cambios de comportamiento entre versiones, parámetros nuevos y errores corregidos | `backend/ocabra/docs_content/changelog.md` |
| `/docs/models` | Cómo rinde cada modelo en este despliegue | `backend/ocabra/docs_content/models.md` |

Las dos se sirven también en Markdown crudo añadiendo `.md` (misma fuente, sin
maquetar: es lo que consumen los agentes). El renderizador vive en
`backend/ocabra/api/docs_pages.py` y soporta un subconjunto de Markdown a
propósito —encabezados, párrafos, listas, reglas, bloques de código, tablas,
negrita, código en línea y enlaces— para no añadir una dependencia; si
necesitas más sintaxis, amplíalo ahí.

**Cuándo tienes que actualizar el changelog.** Siempre que subas de versión por
algo que un cliente pueda notar. En concreto:

- Cambia lo que devuelve o acepta un endpoint, aunque sea compatible.
- Cambia un valor por defecto, un límite o un tope (contexto, salida,
  concurrencia, timeouts).
- Arreglas un bug que el usuario estaba sufriendo: dilo aunque el arreglo sea
  interno, porque es lo que le explica por qué algo fallaba.
- Añades o retiras un endpoint, un backend o una capacidad.

Marca con **Acción** lo que obligue a tocar código del cliente, y escribe desde
su punto de vista: qué le pasaba antes y qué le pasa ahora. Los refactors,
cambios de UI y deuda interna NO van aquí.

Hay dos tests que lo sostienen y que fallarán si te lo saltas:

- `test_el_changelog_menciona_la_version_mas_reciente` — el changelog tiene que
  mencionar la serie de la versión servida, para que no se quede viejo al subir
  versión.
- `test_la_referencia_documenta_todos_los_endpoints_de_batches` — la tabla de
  Batches de la descripción de `/docs` (en `backend/ocabra/main.py`,
  `_API_DESCRIPTION`) tiene que listar todo lo que hay en `ALLOWED_ENDPOINTS`.

Ojo con el proxy: las subrutas de `/docs` necesitan su propia regla en
`caddy/Caddyfile` (`handle /docs/*`). Los tests cubren el enrutado de FastAPI,
no el de Caddy, así que una página puede pasar los tests y dar 404 de puertas
afuera.

## Configuración (.env frente al panel)

`.env.example` es corto: solo lo que escribe `setup.sh` y lo opcional de la
instalación. La referencia de todas las variables es `docs/config-reference.env`
(fuente) → `docs/CONFIG.md` (generado con `backend/scripts/gen_config_docs.py`;
un test falla si queda viejo). `backend/ocabra/config_catalog.py` dice dónde se
cambia cada una: lo que guarda el panel va a `server_config` y **gana a `.env`**
en cada arranque; si el panel empieza a guardar un ajuste nuevo, añádelo a
`PANEL_LOCATIONS` (otro test lo exige).

## Convenciones obligatorias

- Sigue `docs/CONVENTIONS.md` para nombres, estructura y estilo.
- Sigue `docs/CONTRACTS.md` antes de implementar interfaces entre módulos.
- **Producción corre de `/docker/ocabra`** y otras sesiones pueden dejar ahí
  cambios sin commitear: trabaja en un worktree propio, haz `git add` solo de
  tus ficheros y construye imágenes desde un worktree limpio
  (`docker compose build` copia el árbol de trabajo entero, no `HEAD`).
- Todos los endpoints nuevos deben tener docstring con descripción, parámetros y respuesta.
- Usa `async/await` en todo el backend. No código síncrono en handlers de FastAPI.
- Los modelos SQLAlchemy van en `backend/ocabra/db/`. Los schemas Pydantic van en `backend/ocabra/schemas/`.

## Estructura de directorios resumida

```
ocabra/
├── backend/
│   ├── ocabra/
│   │   ├── main.py           # App FastAPI, arranque/parada, registro de routers
│   │   ├── config.py         # Settings (pydantic-settings) y APP_VERSION
│   │   ├── api/openai/       # Compatibilidad OpenAI /v1/* (chat, audio, imágenes, batches, files, realtime…)
│   │   ├── api/ollama/       # Compatibilidad Ollama /api/*
│   │   ├── api/internal/     # API de administración /ocabra/*
│   │   ├── core/             # model_manager, scheduler, gpu_manager, worker_pool, admisión,
│   │   │                     # federación, presets/VRAM, instalador de backends, cloud…
│   │   ├── backends/         # Un adaptador por motor (llama.cpp, vLLM, whisper, diffusers…)
│   │   ├── workers/          # Wrappers de proceso de algunos motores (llama.cpp, sglang, trt-llm)
│   │   ├── agents/           # Agentes + clientes MCP
│   │   ├── registry/         # HuggingFace, Ollama registry, escaneo local
│   │   ├── stats/            # Métricas, energía, actividad en vivo, agregación
│   │   ├── docker_agent/     # Servicio aparte con el socket de Docker (la api no lo tiene)
│   │   ├── docs_content/     # changelog.md y models.md que sirve /docs
│   │   ├── db/               # Modelos SQLAlchemy (+ migration_support/ para migraciones)
│   │   └── schemas/          # Schemas Pydantic
│   ├── workers/              # Scripts de worker en Python (diffusers, tts, diarización…)
│   ├── alembic/              # Migraciones
│   └── tests/
├── frontend/src/             # pages/, components/, api/ (cliente tipado), stores/ (Zustand), types/
├── gateway/                  # Proxy autenticado a los servicios interactivos (ComfyUI, A1111…)
├── hw-monitor/               # Monitor de hardware del host
├── services/                 # Imágenes de servicios interactivos
├── caddy/                    # Proxy de entrada
└── docs/                     # tareas/ (pendiente), PLAN, CONTRACTS, CONVENTIONS, tasks/ (planes), archive/
```

## Lo que NO debes hacer

- No hagas `git push` sin indicación explícita del usuario.
- No borres migraciones de Alembic existentes.
- No guardes historiales de conversación ni el contenido de las peticiones
  más allá de lo que piden Files/Batches (que sí se guardan en disco, con
  retención) y respeta el modo de privacidad (`privacy_mode`). Única
  excepción, pedida por el usuario: el tráfico del **runner de benchmarks**
  (solo con su clave de servicio, datasets propios) se guarda comprimido en
  `benchmark_captures`/`benchmark_artifacts` hasta que se borra a mano desde
  Benchmarks → Ejecuciones. Nunca amplíes esa captura a otras claves.
  Cachés que hacen que la app funcione mejor (p. ej. el audio TTS de las
  frases que el cliente pide cachear, `core/tts_cache.py`): en modo normal
  se pueden escribir en disco, **siempre con caducidad y limpieza
  automática** cuando pasa el tiempo en que son válidas; en `zero_data`,
  **solo en memoria** (y lo que hubiera en disco se borra).
- No instales dependencias globales; usa el entorno del proyecto.
- No modifiques `docker-compose.yml` sin entender el impacto en otros servicios.
- No uses `time.sleep()` en código async; usa `asyncio.sleep()`.
- No escribas ficheros de modelos IA (*.safetensors, *.gguf, etc.) en el repo.

## Flujo de trabajo recomendado

1. Mira la línea de `docs/tareas/` del tema (`tareas ver <línea>`, `tareas detalle
   <línea> <n>`), apunta ahí lo que hagas y cambia el estado al acabar.
2. Consulta `docs/CONTRACTS.md` para las interfaces que consumes o produces.
3. Implementa siguiendo `docs/CONVENTIONS.md`, en un worktree propio.
4. Escribe tests y pasa `ruff check` y los tests de backend y frontend.
5. Si el cambio lo nota un cliente: sube versión y anota el changelog (ver arriba).
