# oCabra — índice de la API

Una línea por ruta: método, ruta, qué hace y quién puede llamarla. Los
esquemas de petición y respuesta **no** están aquí:

- **API pública** (`/v1/*`, `/api/*`, sistema): Swagger en `/docs` (y
  `/openapi.json`), con la descripción general, los routers `recomendado-*`,
  Batches, las cabeceras `X-Ocabra-*` y los formatos de error.
- **Cambios entre versiones**: `/docs/changelog` (fuente
  `backend/ocabra/docs_content/changelog.md`). **Rendimiento por modelo**:
  `/docs/models`. Las dos también en Markdown crudo añadiendo `.md`.
- **API interna** (`/ocabra/*`, la que usa el panel): se registra con
  `include_in_schema=False`, así que **no sale en Swagger**. Sus esquemas son
  los modelos Pydantic de `backend/ocabra/schemas/` y de cada módulo de
  `backend/ocabra/api/internal/`, y cada endpoint lleva docstring.

La versión servida la devuelven `GET /version` y `GET /health`; vive en
`APP_VERSION` (`backend/ocabra/config.py`).

**Mantenimiento.** `backend/tests/test_api_md.py` falla si una ruta de la
aplicación no aparece aquí o si aquí aparece una ruta que ya no existe. La
columna «Qué hace» es el `summary` (o la primera línea del docstring) del
endpoint en el código.

---

## Acceso

Todo pasa por Caddy en el puerto 8484 del host (`/v1`, `/api`, `/ocabra`,
`/health`, `/ready`, `/version`, `/docs`, `/metrics`; el resto es el panel).

Cómo se identifica una petición (`get_current_user` en
`backend/ocabra/api/_deps_auth.py`), por orden:

1. `X-Ocabra-Internal-Token`: llamadas del propio proceso (el procesador de
   Batches), las únicas que pueden actuar como otro usuario.
2. `X-Gateway-Token` = `GATEWAY_SERVICE_TOKEN`: servicios acompañantes
   (gateway, TRELLIS.2). Identidad `model_manager`, sin suplantación.
3. Cookie `ocabra_session` (JWT del panel; se obtiene con
   `POST /ocabra/auth/login`).
4. `Authorization: Bearer <api key>`. Un JWT en esta cabecera se rechaza: los
   JWT solo viajan en la cookie.
5. Anónimo, solo si `REQUIRE_API_KEY_OPENAI` / `REQUIRE_API_KEY_OLLAMA` están
   a `false` (afecta a `/v1` y `/api` respectivamente).

Valores de la columna **Acceso**:

| Valor | Significado |
|---|---|
| pública | Sin autenticación |
| clave | API key o cookie (anónimo si la clave no es obligatoria); además, el modelo pedido tiene que estar en los grupos del usuario |
| `user` | Cualquier usuario autenticado (401 si es anónimo) |
| `model_manager` | Rol `model_manager` o superior (403 si no) |
| `system_admin` | Solo administradores |
| cookie de sesión / token del túnel | WebSockets que validan dentro del handler |

Los roles son jerárquicos: `user` < `model_manager` < `system_admin`.

```bash
# Panel / API interna: login con cookie
curl -c cookies.txt -X POST http://localhost:8484/ocabra/auth/login \
  -H "Content-Type: application/json" -d '{"username":"…","password":"…"}'
curl -b cookies.txt http://localhost:8484/ocabra/models

# API pública: clave
curl -H "Authorization: Bearer sk-…" http://localhost:8484/v1/models
```

## Convenciones comunes

- **Cabeceras de respuesta.** Las rutas de `/v1` que llevan a un modelo
  devuelven `X-Ocabra-Model-Status`, `X-Ocabra-Model-Id` y, según el caso,
  `X-Ocabra-Expected-Wait-Seconds`, `X-Ocabra-Load-Queue-Depth`,
  `X-Ocabra-Load-Active`, `X-Ocabra-Was-Cold-Start`,
  `X-Ocabra-Load-Duration-Ms`, `X-Ocabra-Router`, `X-Ocabra-Router-Target`,
  `X-Ocabra-Slot-Queue-Saturated` / `-In-Flight` / `-Count` y
  `X-Ocabra-KV-Queue-Saturated` / `-Capacity-Tokens` / `-Reserved-Tokens`.
  Toda respuesta lleva `X-Ocabra-Privacy`. Definición de cada una:
  `OCABRA_MODEL_HEADERS` en `backend/ocabra/api/openai/_deps.py`, que es
  lo que publica Swagger.
- **Cabeceras de petición.** `X-Ocabra-Node: <nodo>|local` fuerza dónde se
  sirve con federación (para clientes que solo dejan cambiar la URL base, el
  prefijo `/_node/<nodo>/v1/...` hace lo mismo; vale delante de `/v1/`,
  `/api/`, `/health`, `/version` y `/ready`); `X-Ocabra-Stream-Events: true`,
  `X-Ocabra-Allowed-Tools` y `X-Ocabra-Require-Approval` afectan a los
  agentes (`agent/<slug>`).
- **Streaming.** Los SSE intercalan comentarios `: {"event":
  "ocabra.model_loading" | "ocabra.model_ready" | "ocabra.slot_queued", …}`
  que los parsers estrictos ignoran. Un rechazo antes del primer byte llega
  como HTTP 4xx/5xx normal; un fallo a mitad, como `data: {"error": …}`.
- **Errores.** `/v1` y `/api` devuelven un objeto `error` (`message`, `type`,
  `code`), casi siempre dentro de `detail` (`{"detail": {"error": {…}}}`,
  que es como lo emite `HTTPException`); `/ocabra` devuelve
  `{"detail": "…"}`. Las condiciones transitorias (cargando, al límite de
  concurrencia → 429 `model_at_capacity`, circuit breaker, mantenimiento)
  llevan `Retry-After`; las permanentes no.
- **Claves de fondo.** Una clave con `request_class: "background"` (se elige
  al crearla o con `PATCH …/keys/{key_id}`) hace trabajo de fondo: cede el
  turno a las peticiones interactivas y, mientras las haya, no expulsa
  modelos (solo carga en VRAM libre). Si hay tráfico interactivo en su modelo
  o su GPU y se prevé que acabe antes de `BACKGROUND_QUEUE_MAX_WAIT_S` (60 s
  por defecto; Ajustes → Prioridades), espera en la cola; si no, responde 503
  `background_waiting` con `Retry-After` ≈ lo que se prevé que falta, y el
  cliente reintenta. Sin ningún tráfico interactivo se atiende y carga como
  una petición normal (puede hacer sitio expulsando modelos ociosos). Ni
  ella ni los lotes suben de prioridad por esperar.

## Sistema y documentación

`/metrics` solo responde desde redes privadas: Caddy devuelve 403 a cualquier otra IP.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/openapi.json` | Esquema OpenAPI de la API pública | pública |
| GET | `/docs` | Swagger UI | pública |
| GET | `/docs/oauth2-redirect` | Redirección OAuth2 de Swagger UI | pública |
| GET | `/redoc` | ReDoc | pública |
| GET | `/health` | Quick liveness check. Always returns 200 if the process is running | pública |
| GET | `/version` | Version of the running server, for clients that probe `/version` | pública |
| GET | `/ready` | Readiness check. Returns 200 only when all dependencies are healthy | pública |
| GET | `/docs/{pagina}.md` | Devuelve la fuente en Markdown de una página de documentación | pública |
| GET | `/docs/{pagina}` | Renderiza una página de documentación en prosa como HTML | pública |
| GET | `/metrics` | Prometheus metrics | pública |

## OpenAI — modelos, texto y embeddings (`/v1`)

`model` acepta un `profile_id` (recomendado), un router `recomendado-*`, un agente `agent/<slug>` o, mientras `LEGACY_MODEL_ID_FALLBACK` siga activo, un model_id canónico.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/v1/models` | List models | clave |
| GET | `/v1/models/{model_id:path}` | Retrieve a model | clave |
| POST | `/v1/chat/completions` | Create chat completion | clave |
| POST | `/v1/completions` | Create text completion | clave |
| POST | `/v1/embeddings` | Create embeddings | clave |
| POST | `/v1/pooling` | Run pooling on a model | clave |
| POST | `/v1/score` | Score text pairs | clave |
| POST | `/v1/rerank` | Rerank documents for a query | clave |
| POST | `/v1/classify` | Classify inputs with a classification model | clave |

## OpenAI — imagen y audio (`/v1`)

`/v1/images/files/{name}` es pública a propósito: es la URL que devuelve `response_format=url`, con nombre aleatorio y caducidad (`IMAGE_URL_TTL_SECONDS`).

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| POST | `/v1/images/generations` | Create image | clave |
| POST | `/v1/images/edits` | Edit image | clave |
| POST | `/v1/images/upscale` | Upscale an image | clave |
| GET | `/v1/images/files/{name}` | Retrieve a generated image | pública |
| POST | `/v1/audio/transcriptions` | Transcribe audio | clave |
| GET | `/v1/audio/voices` | List TTS voices for a model | clave |
| POST | `/v1/audio/speech` | Generate speech | clave |
| POST | `/v1/audio/generate` | Generate music | clave |

## OpenAI — vídeo (`/v1/videos`)

Asíncrona, como la de OpenAI: `POST` encola y devuelve el objeto `video` en `queued`; se consulta hasta `completed` y se descarga el MP4 (con audio). `input_reference` anima una imagen (primer fotograma) y `last_frame` (extensión) fija el último. No disponible en nodos `zero_data`.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| POST | `/v1/videos` | Create a video | clave |
| GET | `/v1/videos` | List videos | clave |
| GET | `/v1/videos/{video_id}` | Retrieve a video | clave |
| GET | `/v1/videos/{video_id}/content` | Download video content | clave |
| DELETE | `/v1/videos/{video_id}` | Delete a video | clave |

## OpenAI — Realtime (`/v1/realtime`)

WebSocket con el protocolo de eventos de OpenAI Realtime. La clave va en `Authorization: Bearer` o en el subprotocolo que usa OpenAI. `model` acepta un perfil, un router o un agente (`agent/<slug>`). Los eventos y extensiones de oCabra (`session.model_status`, `response.thinking`, sonidos de espera, `answer_cue`, `error_cue`, `status_phrases`, `thinking_min_wait_s`, `response.stage`, `tts_model`, `speed`, cierre de turnos vacíos) están en la sección «Realtime (voz)» de `/docs` y en la ficha de `/v1/realtime` del Swagger.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| WS | `/v1/realtime` | OpenAI Realtime API WebSocket endpoint | clave |

## OpenAI — Files y Batches (`/v1`)

Desactivados en modo de privacidad `zero_data`. Qué endpoints admite un lote: tabla de Batches en `/docs` (`ALLOWED_ENDPOINTS` en `api/openai/batches.py`).

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| POST | `/v1/files` | Upload a file | clave |
| GET | `/v1/files` | List uploaded files | clave |
| GET | `/v1/files/{file_id}` | Retrieve file metadata | clave |
| GET | `/v1/files/{file_id}/content` | Download file content | clave |
| DELETE | `/v1/files/{file_id}` | Delete a file | clave |
| POST | `/v1/batches` | Create a batch | clave |
| GET | `/v1/batches/{batch_id}` | Retrieve a batch | clave |
| GET | `/v1/batches` | List batches | clave |
| POST | `/v1/batches/{batch_id}/cancel` | Cancel a batch | clave |

## Ollama (`/api`)

Formato de Ollama sobre cualquier backend de oCabra, no solo sobre el daemon Ollama.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/api/tags` | List models | clave |
| GET | `/api/ps` | List running models | clave |
| POST | `/api/show` | Show model details | clave |
| POST | `/api/pull` | Pull a model | clave · `model_manager` |
| POST | `/api/generate` | Generate completion | clave |
| POST | `/api/chat` | Create chat completion | clave |
| POST | `/api/embeddings` | Create embeddings (legacy) | clave |
| POST | `/api/embed` | Create embeddings | clave |
| DELETE | `/api/delete` | Delete a model | clave · `model_manager` |
| GET | `/api/version` | Server version (Ollama-compatible) | pública |

## Autenticación, usuarios y grupos

### Login con OIDC (Keycloak…)

Opcional (`OIDC_ENABLED`, variables `OIDC_*` en `docs/CONFIG.md`; despliegue
con el SSO de Makespace en `docs/sso-makespace.md`). El login con contraseña
sigue funcionando; el panel añade el botón «Entrar con …».

- **Flujo del panel:** authorization code + PKCE (S256), `state` y `nonce`.
  URL de vuelta: `<PUBLIC_URL>/ocabra/auth/oidc/callback` (o
  `OIDC_REDIRECT_URI`). Se valida firma, emisor, audiencia y caducidad.
- **Acceso:** con `OIDC_REQUIRED_GROUPS`/`OIDC_DENIED_GROUPS` el claim
  `groups` tiene que traer los obligatorios y ninguno de los prohibidos, en el
  login y en el intercambio de token (`not_a_member`, `member_suspended`).
- **Identidad y migración:** la persona es `(iss, sub)`, nunca el email. La
  primera vez se vincula sola a la cuenta cuyo usuario es
  `preferred_username` **y** cuyo email es el del token, aunque el
  proveedor no lo marque como verificado (las cuentas locales tampoco lo
  estaban; `OIDC_LINK_BY=email+username`). Si el usuario del proveedor es
  el propio email (el SSO de Makespace), basta el email verificado. Si una cuenta coincide solo a medias, no se
  vincula ni se duplica (`link_required`): la persona entra con su contraseña
  y la vincula en «API Keys» → «Vincular con el SSO»
  (`GET /ocabra/auth/oidc/login?link=true`, exige sesión). Sin ninguna
  cuenta parecida se crea una (`OIDC_AUTO_CREATE`), sin contraseña.
  Un administrador deshace un vínculo con `DELETE /ocabra/users/{id}/oidc`.
- **Rol:** con `OIDC_SYNC_ROLE` se recalcula en cada login desde los roles
  del cliente (`resource_access.<cliente>.roles`): `system_admin`,
  `model_manager`, y si no hay ninguno, `user`. Se retira cuando desaparece;
  nunca se degrada al último `system_admin` activo. Roles del reino o de
  otros clientes no conceden nada.
- **Cierre de sesión:** `POST /ocabra/auth/logout` de una sesión abierta con
  el SSO devuelve `end_session_url`; el panel manda allí el navegador para
  cerrar también la sesión del proveedor, que vuelve a `/login`.
- **Errores:** el navegador vuelve a `/login?oidc_error=<code>` (o, al
  vincular, a la página de origen): `provider_error`, `state_mismatch`,
  `token_exchange_failed`, `invalid_token`, `not_a_member`,
  `member_suspended`, `link_required`, `session_required`,
  `account_conflict`, `account_disabled`, `not_registered`,
  `provider_unreachable`, `provider_misconfigured`.
- **Intercambio de token (integradores):** `POST
  /ocabra/auth/oidc/token-exchange` con `{ "subject_token": "<access token>" }`.
  El token tiene que estar firmado por el proveedor, sin caducar, con
  `OIDC_EXCHANGE_AUDIENCE` (por defecto `ocabra`) en `aud` y cumplir los
  grupos; si `OIDC_EXCHANGE_ALLOWED_CLIENTS` está puesto, su `azp` tiene que
  estar en la lista. Devuelve una clave raíz (`origin: "oidc_exchange"`) del
  usuario del token, por defecto con `keys:manage` + scopes de inferencia y
  30 días (1–90 con `expires_in_days`); `name` por defecto es el `azp`.
  `revoke_previous: true` revoca antes las claves anteriores con ese nombre
  obtenidas por intercambio (y sus hijas).

### Jerarquía de API keys

Una clave creada **con otra clave** (`POST /ocabra/auth/keys` autenticado con
`Authorization: Bearer <clave>`) queda como hija de ella (`parent_key_id`).
Pensado para integradores (Fulcrum, Coder) que reciben una clave del usuario y
crean una por contenedor o workspace:

- Con una API key, `GET /ocabra/auth/keys` devuelve **solo su descendencia**
  (hijas, nietas…), y `DELETE /ocabra/auth/keys/{id}` solo acepta la propia
  clave o una descendiente; cualquier otra da 404. Con sesión del panel se ve y
  se revoca todo, como siempre.
- Revocar una clave revoca **toda su descendencia** (también desde el panel y
  desde la administración). Borrar la fila (purga de revocadas) borra las de
  sus hijas.
- Una hija nunca caduca después que su madre, nunca tiene más rol ni más
  scopes, y sin `scopes` explícitos hereda los de la madre **menos
  `keys:manage`**.
- Scope `keys:manage`: crear, listar y revocar descendientes (`GET`/`POST
  /ocabra/auth/keys`, `DELETE /ocabra/auth/keys/*`). Una clave **hija** solo
  puede gestionar claves si lleva `keys:manage` escrito en sus scopes (ni sin
  scopes ni con `admin` basta). Las claves raíz (creadas desde el panel) siguen
  como antes: sin scopes pueden gestionar claves. Cualquier clave puede
  revocarse a sí misma si su scope le deja llamar al `DELETE`.
- `GET /ocabra/auth/me` con una clave devuelve `key_id` y `parent_key_id`.
- Usa el `name` para identificarlas en el panel (p. ej. `fulcrum:<contenedor>`):
  el panel las muestra agrupadas bajo su madre.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| POST | `/ocabra/auth/login` | Login | pública |
| POST | `/ocabra/auth/logout` | Logout | pública |
| GET | `/ocabra/auth/me` | Get current user | `user` |
| GET | `/ocabra/auth/oidc/config` | OIDC login settings for the login page | pública |
| GET | `/ocabra/auth/oidc/login` | Start the OIDC login (302 to the provider; `next`, `remember`) | pública |
| GET | `/ocabra/auth/oidc/callback` | OIDC login callback (links/creates the account, sets the session, 302 to the panel or `/login?oidc_error=<code>`) | pública |
| POST | `/ocabra/auth/oidc/token-exchange` | Exchange an OIDC access token (audience `OIDC_EXCHANGE_AUDIENCE`) for a root API key with `keys:manage` | token OIDC |
| PUT | `/ocabra/auth/password` | Change own password | `user` |
| GET | `/ocabra/auth/keys` | List own API keys (with an API key: only its descendants; each key carries `parent_key_id`) | `user` |
| GET | `/ocabra/auth/scopes` | Catalogue of API key scopes (named scopes, presets, endpoint-rule syntax) | `user` |
| POST | `/ocabra/auth/keys` | Create API key (`max_role` caps its permissions below the owner's; `scopes` limits which endpoints it may call, null = all its role allows; a key created with a key never exceeds the creating key's role nor its scopes, becomes its child (`parent_key_id`) and never expires after it; it inherits the creator's scopes except `keys:manage`) | `user` |
| DELETE | `/ocabra/auth/keys/revoked` | Delete own revoked API keys (with an API key: only its revoked descendants) | `user` |
| PATCH | `/ocabra/auth/keys/{key_id}` | Change the request class (`interactive`/`background`) the role cap (`max_role`, null = none) or the scopes (`scopes`, null = none) of an own API key (session only) | `user` |
| DELETE | `/ocabra/auth/keys/{key_id}` | Revoke API key and all its descendants (with an API key: only itself or a descendant, otherwise 404) | `user` |
| GET | `/ocabra/users` | List all users | `system_admin` |
| POST | `/ocabra/users` | Create a new user | `system_admin` |
| GET | `/ocabra/users/{user_id}` | Get a user by ID | `system_admin` |
| PATCH | `/ocabra/users/{user_id}` | Update a user's role, active status, or email | `system_admin` |
| DELETE | `/ocabra/users/{user_id}` | Delete a user | `system_admin` |
| POST | `/ocabra/users/{user_id}/reset-password` | Reset a user's password | `system_admin` |
| DELETE | `/ocabra/users/{user_id}/oidc` | Unlink a user from their OIDC identity | `system_admin` |
| GET | `/ocabra/users/{user_id}/keys` | List all API keys for a user (without the raw key value) | `system_admin` |
| GET | `/ocabra/api-keys` | List every API key across all users, with owner info | `system_admin` |
| DELETE | `/ocabra/api-keys/revoked` | Permanently delete every revoked API key across all users | `system_admin` |
| POST | `/ocabra/api-keys/reassign` | Reassign one or more API keys to a different owner (bulk action; a key takes its descendants with it) | `system_admin` |
| PATCH | `/ocabra/users/{user_id}/keys/{key_id}` | Change the request class (`interactive`/`background`), the role cap (`max_role`) or the scopes (`scopes`) of a user's API key | `system_admin` |
| DELETE | `/ocabra/users/{user_id}/keys/{key_id}` | Revoke a specific API key belonging to a user (and all its descendants) | `system_admin` |
| POST | `/ocabra/users/{user_id}/keys` | Create an API key for a specific user, optionally capped with `max_role` and limited to some endpoints with `scopes` (admin only) | `system_admin` |
| GET | `/ocabra/groups` | List all groups with member and model counts | `system_admin` |
| POST | `/ocabra/groups` | Create a new group | `system_admin` |
| PATCH | `/ocabra/groups/{group_id}` | Update a group's name or description | `system_admin` |
| DELETE | `/ocabra/groups/{group_id}` | Delete a group | `system_admin` |
| GET | `/ocabra/groups/{group_id}/models` | List all model IDs assigned to a group | `system_admin` |
| POST | `/ocabra/groups/{group_id}/models` | Add a model to a group | `system_admin` |
| DELETE | `/ocabra/groups/{group_id}/models/{model_id:path}` | Remove a model from a group | `system_admin` |
| GET | `/ocabra/groups/{group_id}/members` | List all members of a group | `system_admin` |
| POST | `/ocabra/groups/{group_id}/members` | Add a user to a group | `system_admin` |
| DELETE | `/ocabra/groups/{group_id}/members/{user_id}` | Remove a user from a group | `system_admin` |

## Modelos

`{model_id:path}` admite `/` (ids como `llama_cpp/gemma4-26b`). `POST …/context` cambia en caliente el contexto de un worker llama.cpp (solo el fork `llamacpp_mks`, con `LLAMA_CPP_LIVE_CONTEXT_ENABLED`). Los modelos lógicos agrupan un mismo fichero servido por varios backends.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/models` | List all models | `user` |
| GET | `/ocabra/models/storage` | Get models storage usage | `user` |
| GET | `/ocabra/models/activity` | Per-model in-flight activity | `user` |
| GET | `/ocabra/models/ollama-runtime` | Ollama runtime placement | `user` |
| GET | `/ocabra/models/{model_id:path}/status` | Model load status | `user` |
| GET | `/ocabra/models/{model_id:path}/capacity` | Model VRAM capacity plan | `user` |
| GET | `/ocabra/models/{model_id:path}/speculative-candidates` | List speculative-decoding draft candidates | `user` |
| GET | `/ocabra/models/{model_id:path}/weights` | Model weights file | `user` |
| PUT | `/ocabra/models/loras/{name}` | Upload a LoRA file in chunks | `system_admin` |
| GET | `/ocabra/models/{model_id:path}/insights` | Measured behaviour of a model, for the model editor | `user` |
| GET | `/ocabra/models/{model_id:path}/config-schema` | Editable options of a model's backend | `user` |
| GET | `/ocabra/models/{model_id:path}` | Get model state | `user` |
| POST | `/ocabra/models` | Register a new model | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/load` | Load model onto GPU | `user` |
| POST | `/ocabra/models/{model_id:path}/smoke-test` | Load a model and send it one minimal request | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/unload` | Unload model from GPU | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/cancel-load` | Cancel an in-progress model load | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/downsize` | Restore a multi-GPU runtime to its one-GPU default | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/context` | Change a loaded llama.cpp worker's context in place | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/maintenance` | Pause or resume new requests for a model | `model_manager` |
| PATCH | `/ocabra/models/{model_id:path}` | Update model configuration | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/preview` | Preview a draft configuration without saving or loading | `user` |
| POST | `/ocabra/models/{model_id:path}/auto-setup` | Plan (and optionally write) runtime presets for the chosen devices | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/auto-placement` | Best layer distribution for one chosen configuration | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/memory-estimate` | Estimate model memory requirements | `user` |
| POST | `/ocabra/models/refresh-tokenizer-fingerprints` | Backfill llama.cpp tokenizer fingerprints | `model_manager` |
| DELETE | `/ocabra/models/{model_id:path}` | Delete a model | `model_manager` |
| POST | `/ocabra/models/{model_id:path}/update` | Re-pull a single installed model | `model_manager` |
| POST | `/ocabra/models/refresh-metadata` | Refresh registry metadata for installed models | `model_manager` |
| POST | `/ocabra/models/update-all` | Re-pull every updatable model | `model_manager` |
| GET | `/ocabra/logical-models` | List logical models | `model_manager` |
| GET | `/ocabra/logical-models/{model_key:path}/compatibility` | Backends that can serve a model's file | `model_manager` |
| POST | `/ocabra/logical-models/{model_key:path}/deployments` | Add a deployment (backend) to a model | `model_manager` |
| DELETE | `/ocabra/logical-models/{model_key:path}/deployments/{backend}` | Remove a deployment from a model | `model_manager` |
| GET | `/ocabra/logical-models/{model_key:path}` | Get a logical model | `model_manager` |
| PATCH | `/ocabra/logical-models/{model_key:path}` | Update a logical model (default backend, display name) | `model_manager` |

## Perfiles, presets y alias de compatibilidad

Los presets (`runtime-presets`) son la escalera de contexto/colocación de un perfil. Los mapas de compatibilidad traducen nombres de OpenAI (`tts-1` + voz, `gpt-image-1`) a perfiles propios.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/models/{model_id:path}/profiles` | List profiles for a model | `user` |
| GET | `/ocabra/profiles` | List all profiles | `user` |
| POST | `/ocabra/models/{model_id:path}/profiles` | Create a profile for a model | `model_manager` |
| GET | `/ocabra/profiles/{profile_id}/runtime-presets` | List profile runtime presets | `user` |
| GET | `/ocabra/profiles/{profile_id}/runtime-presets/resolved` | Resolve profile runtime preset capacities | `user` |
| POST | `/ocabra/profiles/{profile_id}/runtime-presets/preview` | Preview a draft runtime preset's capacity | `user` |
| POST | `/ocabra/profiles/{profile_id}/runtime-presets/{preset_key}/context-probe` | Measure the largest context a runtime preset fits | `model_manager` |
| GET | `/ocabra/profiles/{profile_id}/runtime-presets/{preset_key}/context-probe` | Progress and result of the last context probe of a preset | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/runtime-presets/{preset_key}/context-probe/apply` | Apply the last context probe to the preset | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/runtime-presets/{preset_key}/benchmark` | Measure one runtime preset | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/runtime-presets` | Create profile runtime preset | `model_manager` |
| PATCH | `/ocabra/profiles/{profile_id}/runtime-presets/{preset_key}` | Update profile runtime preset | `model_manager` |
| DELETE | `/ocabra/profiles/{profile_id}/runtime-presets/{preset_key}` | Delete profile runtime preset | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/aliases` | Create hidden profile alias | `model_manager` |
| DELETE | `/ocabra/profiles/{profile_id}/aliases/{alias_id:path}` | Delete profile alias | `model_manager` |
| POST | `/ocabra/profiles` | Create a router profile | `model_manager` |
| GET | `/ocabra/profiles/{profile_id}` | Get profile detail | `user` |
| PATCH | `/ocabra/profiles/{profile_id}` | Update a profile | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/rename` | Rename a profile | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/clone` | Clone a profile | `model_manager` |
| DELETE | `/ocabra/profiles/{profile_id}` | Delete a profile | `model_manager` |
| POST | `/ocabra/profiles/{profile_id}/assets` | Upload an asset to a profile | `model_manager` |
| DELETE | `/ocabra/profiles/{profile_id}/assets/{asset_key}` | Delete a profile asset | `model_manager` |
| GET | `/ocabra/openai-tts-voice-map` | List OpenAI TTS voice-name compatibility pins | `model_manager` |
| PUT | `/ocabra/openai-tts-voice-map/{openai_model}/{voice_name}` | Pin an OpenAI (model, voice) pair to one of oCabra's own profiles | `model_manager` |
| DELETE | `/ocabra/openai-tts-voice-map/{openai_model}/{voice_name}` | Remove an OpenAI TTS voice-name compatibility pin | `model_manager` |
| GET | `/ocabra/openai-image-model-map` | List OpenAI image model-name compatibility pins | `model_manager` |
| PUT | `/ocabra/openai-image-model-map/{openai_model}` | Pin an OpenAI image model name to one of oCabra's own profiles | `model_manager` |
| DELETE | `/ocabra/openai-image-model-map/{openai_model}` | Remove an OpenAI image model-name compatibility pin | `model_manager` |

## Registro y descargas

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/registry/placement-budget` | Memory a new model can use on this server | `model_manager` |
| GET | `/ocabra/recommendations` | Model + backend pairs recommended for this server | `model_manager` |
| GET | `/ocabra/recommendations/installs` | Progress of recommendation installs | `model_manager` |
| POST | `/ocabra/recommendations/{recommendation_id}/install` | Install a recommended model + backend pair | `model_manager` |
| GET | `/ocabra/registry/hf` | Search HuggingFace models | `model_manager` |
| GET | `/ocabra/registry/hf/search` | Search HuggingFace models | `model_manager` |
| GET | `/ocabra/registry/hf/{repo_id:path}/variants` | List HuggingFace model variants | `model_manager` |
| GET | `/ocabra/registry/hf/{repo_id:path}` | Get HuggingFace model detail | `model_manager` |
| GET | `/ocabra/registry/bitnet` | Search BitNet models | `model_manager` |
| GET | `/ocabra/registry/bitnet/search` | Search BitNet models | `model_manager` |
| GET | `/ocabra/registry/bitnet/{repo_id:path}/variants` | List BitNet model variants | `model_manager` |
| GET | `/ocabra/registry/ollama` | Search Ollama models | `model_manager` |
| GET | `/ocabra/registry/ollama/search` | Search Ollama models | `model_manager` |
| GET | `/ocabra/registry/ollama/{model_name}/variants` | List Ollama model variants | `model_manager` |
| GET | `/ocabra/registry/local` | List local models | `model_manager` |
| POST | `/ocabra/registry/local/register` | Register an already-downloaded model under a chosen backend | `model_manager` |
| GET | `/ocabra/downloads` | List download jobs | `user` |
| POST | `/ocabra/downloads` | Enqueue a download | `model_manager` |
| GET | `/ocabra/downloads/{job_id}` | Get download job | `model_manager` |
| DELETE | `/ocabra/downloads` | Clear download history | `model_manager` |
| DELETE | `/ocabra/downloads/{job_id}` | Cancel a download | `model_manager` |
| GET | `/ocabra/downloads/{job_id}/stream` | Stream download progress | `model_manager` |

## Backends

Instalación por backend en `/data/backends`, desde el registro OCI o desde fuente; `GET …/install` es el mismo flujo como SSE para `EventSource`.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/backends` | List modular backends | `model_manager` |
| GET | `/ocabra/backends/{backend_type}` | Get backend state | `model_manager` |
| POST | `/ocabra/backends/{backend_type}/install` | Install a backend | `model_manager` |
| GET | `/ocabra/backends/{backend_type}/install` | Install a backend (GET alias for EventSource) | `model_manager` |
| POST | `/ocabra/backends/{backend_type}/uninstall` | Uninstall a backend | `model_manager` |
| GET | `/ocabra/backends/{backend_type}/logs` | Fetch install logs | `model_manager` |
| GET | `/ocabra/backends/{backend_type}/published` | Prebuilt image on offer for a backend | `model_manager` |
| POST | `/ocabra/trtllm/compile` | Submit TRT-LLM compilation job | `model_manager` |
| GET | `/ocabra/trtllm/compile` | List TRT-LLM compilation jobs | `model_manager` |
| GET | `/ocabra/trtllm/compile/{job_id}/stream` | Stream compilation progress | `model_manager` |
| DELETE | `/ocabra/trtllm/compile/{job_id}` | Cancel compilation job | `model_manager` |
| DELETE | `/ocabra/trtllm/engines/{engine_name}` | Delete TRT-LLM engine | `model_manager` |
| GET | `/ocabra/trtllm/estimate` | Estimate TRT-LLM VRAM requirements | `user` |

## Benchmarks de aplicaciones

La unidad pausable es una suite de una aplicación para un modelo. Los intentos
contaminados por tráfico interactivo quedan en el histórico, pero no se aceptan
como resultado limpio.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/benchmarks/catalog` | List benchmark applications and suites | `model_manager` |
| POST | `/ocabra/benchmarks/runs` | Queue a benchmark run | `model_manager` |
| GET | `/ocabra/benchmarks/runs` | List benchmark runs | `model_manager` |
| GET | `/ocabra/benchmarks/runs/{run_id}` | Get one benchmark run | `model_manager` |
| GET | `/ocabra/benchmarks/runs/{run_id}/log` | Read the current benchmark log | `model_manager` |
| GET | `/ocabra/benchmarks/speed` | List benchmark speed history by hardware and backend | `model_manager` |
| GET | `/ocabra/benchmarks/providers` | List saved benchmark API providers | `model_manager` |
| POST | `/ocabra/benchmarks/providers` | Add a benchmark API provider | `system_admin` |
| GET | `/ocabra/benchmarks/providers/{provider}/models` | Discover models exposed by a benchmark provider | `model_manager` |
| PUT | `/ocabra/benchmarks/providers/{provider_id}` | Replace a benchmark API provider configuration | `system_admin` |
| DELETE | `/ocabra/benchmarks/providers/{provider_id}` | Delete an unused benchmark API provider | `system_admin` |
| GET | `/ocabra/benchmarks/inference/{run_id}/health` | Internal health endpoint for an active provider run | token interno del runner |
| POST | `/ocabra/benchmarks/inference/{run_id}/v1/{endpoint:path}` | Internal proxy for an active provider run | token interno del runner |
| POST | `/ocabra/benchmarks/runs/{run_id}/retry` | Retry a failed benchmark from its current model | `model_manager` |
| POST | `/ocabra/benchmarks/runs/{run_id}/baseline` | Set the suite comparison baseline | `model_manager` |
| POST | `/ocabra/benchmarks/runs/{run_id}/pause` | Pause a benchmark run | `model_manager` |
| POST | `/ocabra/benchmarks/runs/{run_id}/resume` | Resume a benchmark run | `model_manager` |
| POST | `/ocabra/benchmarks/runs/{run_id}/cancel` | Cancel a benchmark run | `model_manager` |
| GET | `/ocabra/benchmarks/schedules` | List reusable benchmark plans | `model_manager` |
| POST | `/ocabra/benchmarks/schedules` | Create a reusable benchmark plan | `model_manager` |
| PUT | `/ocabra/benchmarks/schedules/{schedule_id}` | Replace a benchmark plan | `model_manager` |
| DELETE | `/ocabra/benchmarks/schedules/{schedule_id}` | Delete a benchmark plan | `model_manager` |
| POST | `/ocabra/benchmarks/schedules/{schedule_id}/run` | Run a benchmark plan now | `model_manager` |
| GET | `/ocabra/benchmarks/captures/summary` | Summarize stored benchmark exchanges and artifacts | `model_manager` |
| GET | `/ocabra/benchmarks/runs/{run_id}/captures/export` | Export a run's captured exchanges as compressed JSONL | `model_manager` |
| GET | `/ocabra/benchmarks/attempts/{attempt_id}/artifacts` | Download the files produced by one attempt | `model_manager` |
| DELETE | `/ocabra/benchmarks/captures` | Delete stored benchmark captures and artifacts | `model_manager` |
| POST | `/ocabra/benchmarks/attempts/{attempt_id}/diagnoses` | Diagnose why a benchmark attempt's cases failed | `model_manager` |
| GET | `/ocabra/benchmarks/diagnoses` | List benchmark failure diagnoses | `model_manager` |
| GET | `/ocabra/benchmarks/diagnoses/{diagnosis_id}` | Read a benchmark failure diagnosis | `model_manager` |
| GET | `/ocabra/benchmarks/diagnoses/{diagnosis_id}/files/{name}` | Download a diagnosis report or training candidates | `model_manager` |
| POST | `/ocabra/benchmarks/diagnoses/{diagnosis_id}/cancel` | Cancel a benchmark failure diagnosis | `model_manager` |
| DELETE | `/ocabra/benchmarks/diagnoses/{diagnosis_id}` | Delete a benchmark failure diagnosis | `model_manager` |

## Entrenamiento (LoRA/QLoRA)

Datasets construidos a partir de recetas y trabajos LoRA/QLoRA en una GPU del
hub o en un pod de RunPod (ver `docs/tasks/training-plan.md`). Las rutas
`/ocabra/training/pod/*` las usa solo el pod del trabajo, con su token.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/training/options` | What can be trained and where | `model_manager` |
| GET | `/ocabra/training/recipes` | Built-in dataset recipes | `model_manager` |
| GET | `/ocabra/training/datasets` | List training datasets | `model_manager` |
| POST | `/ocabra/training/datasets` | Create a dataset from a recipe | `model_manager` |
| GET | `/ocabra/training/datasets/{dataset_id}` | Get a dataset | `model_manager` |
| POST | `/ocabra/training/datasets/{dataset_id}/build` | Build a dataset | `model_manager` |
| GET | `/ocabra/training/datasets/{dataset_id}/log` | Dataset build log | `model_manager` |
| GET | `/ocabra/training/datasets/{dataset_id}/sample` | Sample dataset examples | `model_manager` |
| DELETE | `/ocabra/training/datasets/{dataset_id}` | Delete a dataset | `model_manager` |
| GET | `/ocabra/training/storage` | Disk space of the training volume and what takes it (LoRA, wake words, recordings, firmware, resources); `?refresh=true` measures again | `model_manager` |
| GET | `/ocabra/training/jobs` | List training jobs | `model_manager` |
| POST | `/ocabra/training/jobs` | Queue a training job | `model_manager` |
| GET | `/ocabra/training/jobs/{job_id}` | Get a training job | `model_manager` |
| GET | `/ocabra/training/jobs/{job_id}/log` | Training job log | `model_manager` |
| POST | `/ocabra/training/jobs/{job_id}/cancel` | Cancel a training job | `model_manager` |
| POST | `/ocabra/training/jobs/{job_id}/resume` | Resume from the last checkpoint | `model_manager` |
| POST | `/ocabra/training/jobs/{job_id}/profile` | Serve the trained LoRA | `model_manager` |
| DELETE | `/ocabra/training/jobs/{job_id}` | Delete a finished job | `model_manager` |
| GET | `/ocabra/training/pod/{job_id}/bundle` | Job package for its pod | token del trabajo |
| GET | `/ocabra/training/pod/{job_id}/secrets` | Hugging Face token the pod keeps in memory only | token del trabajo |
| POST | `/ocabra/training/pod/{job_id}/events` | Trainer events and log from the pod | token del trabajo |
| PUT | `/ocabra/training/pod/{job_id}/artifacts/{rel:path}` | Artifact chunk uploaded by the pod | token del trabajo |
| POST | `/ocabra/training/pod/{job_id}/finish` | The pod finished | token del trabajo |

## Palabras de activación (microWakeWord → ESPHome)

Conjuntos de grabaciones del usuario y trabajos que entrenan un modelo
`micro_wake_word` (ver `docs/tasks/wakeword-training-plan.md`). La ruta
`/wakewords/*` no lleva auth: ESPHome la descarga con el token del trabajo en
la ruta (regla propia en Caddy).

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/training/wakeword/resources` | Wake-word training resources (voices, corpora, negatives, clone engines) | `model_manager` |
| POST | `/ocabra/training/wakeword/preview` | Listen to the wake word before training | `model_manager` |
| GET | `/ocabra/training/wakeword/sample-sets` | List wake-word sample sets | `model_manager` |
| POST | `/ocabra/training/wakeword/sample-sets` | Create a sample set | `model_manager` |
| GET | `/ocabra/training/wakeword/sample-sets/{set_id}` | Get a sample set | `model_manager` |
| PATCH | `/ocabra/training/wakeword/sample-sets/{set_id}` | Rename a sample set (`{name}`, 1–120 chars) | `model_manager` |
| DELETE | `/ocabra/training/wakeword/sample-sets/{set_id}` | Delete a sample set | `model_manager` |
| POST | `/ocabra/training/wakeword/sample-sets/{set_id}/files` | Upload recordings (audio files or a ZIP) | `model_manager` |
| GET | `/ocabra/training/wakeword/sample-sets/{set_id}/files` | List recordings | `model_manager` |
| GET | `/ocabra/training/wakeword/sample-sets/{set_id}/files/{name}` | Listen to a recording | `model_manager` |
| DELETE | `/ocabra/training/wakeword/sample-sets/{set_id}/files/{name}` | Delete a recording | `model_manager` |
| GET | `/ocabra/training/wakeword/jobs` | List wake-word jobs | `model_manager` |
| POST | `/ocabra/training/wakeword/jobs` | Train a wake word | `model_manager` |
| GET | `/ocabra/training/wakeword/jobs/{job_id}` | Get a wake-word job | `model_manager` |
| PATCH | `/ocabra/training/wakeword/jobs/{job_id}` | Rename a job (`{name}`, 1–120 chars) | `model_manager` |
| GET | `/ocabra/training/wakeword/jobs/{job_id}/samples/{folder}/{name}` | Listen to a job clip (`seen`/`holdout`/`adversarial`; worst cases of the evaluation in `report.by_source.*.examples`) | `model_manager` |
| POST | `/ocabra/training/wakeword/jobs/{job_id}/cancel` | Cancel a wake-word job | `model_manager` |
| DELETE | `/ocabra/training/wakeword/jobs/{job_id}` | Delete a job | `model_manager` |
| GET | `/ocabra/training/wakeword/jobs/{job_id}/log` | Wake-word job log | `model_manager` |
| POST | `/ocabra/training/wakeword/jobs/{job_id}/iterate` | Improve a job (new job from another with changes) | `model_manager` |
| GET | `/ocabra/training/wakeword/jobs/{job_id}/download/{what}` | Download the trained model (tflite, json or zip) | `model_manager` |
| POST | `/ocabra/training/wakeword/near-misses` | Suggest near-miss phrases (oCabra chat model, caller's credentials) | `model_manager` |
| POST | `/ocabra/training/wakeword/estimate` | Estimate a job's duration per stage (measured rates or defaults) | `model_manager` |
| PATCH | `/ocabra/training/wakeword/jobs/{job_id}/cutoff` | Save the served threshold (rewrites the ESPHome manifest) | `model_manager` |
| POST | `/ocabra/training/wakeword/jobs/{job_id}/test` | Try the trained model on a recording (≤15 s) | `model_manager` |
| GET | `/ocabra/training/wakeword/devices/boards` | Boards the recorder firmware supports (and whether it is published here) | `model_manager` |
| GET | `/ocabra/training/wakeword/devices/firmware/{board}` | Recorder firmware image (flash at 0x0; `X-Nvs-Offset` says where the NVS goes) | `model_manager` |
| GET | `/ocabra/training/wakeword/devices` | The caller's recorder boards (admin: all), with connection and mic level | `model_manager` |
| POST | `/ocabra/training/wakeword/devices` | Register a recorder board (`{name, board}`) | `model_manager` |
| GET | `/ocabra/training/wakeword/devices/{device_id}` | One board: connected, monitor, `level_dbfs` | `model_manager` (dueño) |
| PATCH | `/ocabra/training/wakeword/devices/{device_id}` | Rename a board | `model_manager` (dueño) |
| DELETE | `/ocabra/training/wakeword/devices/{device_id}` | Forget a board (its token stops working) | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/token` | New token + WebSocket URL for a custom firmware (`{url, token}`; the old token stops working; no firmware image needed) | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/install` | NVS image with WiFi, URL and a new token (`{ssid, password}`; the password is not stored) | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/monitor` | Turn the mic level meter on/off (`{on}`) | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/capture` | Record with the board's mic and return the WAV (`{ms}`; the UI uploads it to a set) | `model_manager` (dueño) |
| GET | `/ocabra/training/wakeword/devices/{device_id}/listen` | Try a trained wake word live on the board (`?job_id&seconds`; SSE with `score`/`detection`) | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/gain` | Set the board's mic gain (`{db}` analog 0–37.5 dB, `{factor}` digital ×1–×64; kept across reboots) | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/measure` | Record and return mic levels (voice, background, peak, clipping), not the audio | `model_manager` (dueño) |
| POST | `/ocabra/training/wakeword/devices/{device_id}/advice` | Gain advice from three measurements (`{noise, near, far}`) | `model_manager` (dueño) |
| WS | `/ocabra/training/wakeword/devices/ws` | The recorder firmware's connection (`Authorization: Bearer owd_…`) | token de la placa |
| GET | `/wakewords/{job_id}/{token}/{filename}` | Trained wake word for ESPHome (`<slug>.json` / `<slug>.tflite`) | token en la ruta (sin auth) |

### Firmwares propios

Una placa no tiene por qué llevar el firmware grabadora de oCabra: un firmware
propio (por ejemplo, el de GLaDOS en una ESP32-S3-BOX-3, placa
`glados-box3`) puede hacer de grabadora si habla el mismo protocolo. Para esas
placas (`custom_firmware: true` en `/devices/boards` y en `/devices`) oCabra no
publica imagen ni ofrece instalarla (`/firmware/{board}` da 404 e `/install`,
409); el flujo es:

1. `POST /ocabra/training/wakeword/devices` con `{name, board: "glados-box3"}`.
2. `POST /ocabra/training/wakeword/devices/{id}/token` →
   `{"url": "wss://<host público>/ocabra/training/wakeword/devices/ws", "token": "owd_…"}`.
   El host sale de `WAKEWORD_PUBLIC_BASE_URL`, si no de `PUBLIC_URL`, y si no
   del que usó quien pregunta. Cada llamada invalida el token anterior y
   desconecta la placa si estaba conectada con él; el token solo se ve en esa
   respuesta (se guarda su hash). Funciona también con placas del firmware
   grabadora, para rotar un token filtrado.
3. El firmware abre el WebSocket con `Authorization: Bearer <token>` y habla el
   protocolo de `backend/ocabra/core/wakeword_devices.py`:
   - Placa → oCabra (texto JSON): `hello` `{board, fw, mac, sample_rate, bits, channels}`
     nada más conectar; `level` `{dbfs}` cada 250 ms mientras el monitor esté
     activo; `recorded` `{id}` al acabar una toma; `gain` `{db, db_min, db_max, factor}`
     al confirmar la ganancia (y conviene mandarla tras el `hello`); `button`
     si tiene un botón para grabar una toma.
   - Placa → oCabra (binario): el audio de la toma en curso, PCM 16 bits LE,
     mono, 16 kHz.
   - oCabra → placa: `record` `{id, ms, countdown?}`, `stop`, `monitor` `{on}`,
     `gain` `{db?, factor?}` (responder antes de 5 s) y `signal` `{what: "detection"}`.

Con eso la interfaz la trata como a cualquier otra placa: nivel, ganancia,
calibración, grabación de tomas y prueba en directo.

## Daemon Ollama

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/ollama/version` | Get Ollama daemon version | `model_manager` |
| GET | `/ocabra/ollama/server/update` | Get Ollama server update status | `model_manager` |
| POST | `/ocabra/ollama/server/update` | Update the Ollama daemon container | `system_admin` |
| GET | `/ocabra/ollama/server/settings` | Global settings of the shared Ollama server | `user` |
| POST | `/ocabra/ollama/server/apply-settings` | Apply the global Ollama settings (recreates the daemon) | `system_admin` |

## Servicios interactivos

TRELLIS.2, ComfyUI, A1111, ACE-Step y Unsloth Studio. Los propios servicios llaman a `touch`, `runtime` y `ensure_vram` con `GATEWAY_SERVICE_TOKEN`.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/services` | List all services | `user` |
| GET | `/ocabra/services/{service_id}` | Get service state | `model_manager` |
| PATCH | `/ocabra/services/{service_id}` | Enable or disable a service | `model_manager` |
| POST | `/ocabra/services/{service_id}/refresh` | Refresh service state | `model_manager` |
| PATCH | `/ocabra/services/{service_id}/runtime` | Update service runtime state | `model_manager` |
| POST | `/ocabra/services/{service_id}/touch` | Touch service activity | `model_manager` |
| POST | `/ocabra/services/{service_id}/start` | Start a service | `model_manager` |
| GET | `/ocabra/services/{service_id}/generations` | List service generations | `model_manager` |
| POST | `/ocabra/services/{service_id}/ensure_vram` | Ensure free VRAM on a service's preferred GPU | `model_manager` |
| POST | `/ocabra/services/{service_id}/unload` | Unload service runtime | `model_manager` |

## GPUs, host, estado, sesiones y vídeo

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/gpus` | List all GPUs | `user` |
| GET | `/ocabra/gpus/cuda` | Whether CUDA works on this node (GPUs visible but CUDA broken = models on CPU) | `user` |
| GET | `/ocabra/gpus/hardware` | GPU hardware details | `user` |
| GET | `/ocabra/gpus/{index}` | Get GPU state | `user` |
| GET | `/ocabra/gpus/{index}/stats` | Get GPU historical stats | `user` |
| GET | `/ocabra/gpus/{index}/power-limits` | Get GPU power limit constraints | `user` |
| PATCH | `/ocabra/gpus/{index}/power` | Set GPU power limit and persistence mode | `system_admin` |
| GET | `/ocabra/diagnostics/gpu` | Why this node does or does not use its GPUs (vendor, /dev/dri, what each llama.cpp build sees, problems) | `system_admin` |
| GET | `/ocabra/diagnostics/worker-logs` | llama.cpp worker logs on this node | `system_admin` |
| GET | `/ocabra/diagnostics/worker-logs/{name}` | Tail of a llama.cpp worker log | `system_admin` |
| GET | `/ocabra/status` | Server load snapshot | `user` |
| GET | `/ocabra/host/stats` | Return host CPU and RAM stats. Cached for 2 seconds | `user` |
| POST | `/ocabra/estimate` | Estimate how long an inference request will take | `user` |
| GET | `/ocabra/sessions` | List live Realtime sessions | `system_admin` |
| POST | `/ocabra/sessions/{session_id}/kill` | Force-close a Realtime session | `system_admin` |
| POST | `/ocabra/video/upscale` | Upscale a video segment | `user` |
| POST | `/ocabra/3d/generate` | Generate a 3D model (GLB) from an image | `user` |
| POST | `/ocabra/jobs/{kind}` | Queue a long generation (music, 3D, upscale) and keep its result | `user` |
| GET | `/ocabra/jobs` | List my Playground jobs | `user` |
| GET | `/ocabra/jobs/{job_id}` | Get one Playground job | `user` |
| GET | `/ocabra/jobs/{job_id}/content` | Download a Playground job's result | `user` |
| DELETE | `/ocabra/jobs/{job_id}` | Cancel or delete a Playground job | `user` |
| GET | `/ocabra/tts-cache` | TTS cache status | `system_admin` |
| DELETE | `/ocabra/tts-cache` | Empty the TTS cache | `system_admin` |
| GET | `/ocabra/realtime/music` | List the Realtime waiting music library | `user` |
| GET | `/ocabra/realtime/music/{name}/audio` | Listen to a library track (WAV) | `user` |
| POST | `/ocabra/realtime/music` | Upload a track (mp3/ogg/wav/flac/m4a, ≤ 20 MB; converted) | `system_admin` |
| PATCH | `/ocabra/realtime/music/{name}` | Rename a track | `system_admin` |
| DELETE | `/ocabra/realtime/music/{name}` | Delete a track | `system_admin` |

## Estadísticas

Las rutas `my*` devuelven solo lo del propio usuario; las agregadas por usuario, grupo o clave exigen `model_manager`.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/stats/requests` | Request statistics | `user` |
| GET | `/ocabra/stats/gpu` | GPU usage statistics | `user` |
| GET | `/ocabra/stats/model-churn` | Model loads and evictions | `user` |
| GET | `/ocabra/access-log` | Access log: who did what, from which real IP (panel + services gateway) | `system_admin` |
| POST | `/ocabra/access-log/gateway` | Ingest the services gateway's access events | gateway service token |
| GET | `/ocabra/stats/energy` | Energy statistics | `user` |
| GET | `/ocabra/stats/performance` | Performance statistics | `model_manager` |
| GET | `/ocabra/stats/tokens` | Token statistics | `user` |
| GET | `/ocabra/stats/overview` | Overview statistics | `model_manager` |
| GET | `/ocabra/stats/recent` | Recent requests log | `user` |
| POST | `/ocabra/stats/requests/{request_id}/cancel` | Cancel an in-flight request | `user` |
| GET | `/ocabra/stats/my-recent` | Own recent requests log | `user` |
| GET | `/ocabra/stats/by-user` | Stats aggregated by user | `model_manager` |
| GET | `/ocabra/stats/by-group` | Stats aggregated by group | `model_manager` |
| GET | `/ocabra/stats/batch-vs-interactive` | Batches API vs. direct request volume | `model_manager` |
| GET | `/ocabra/stats/batch-priority-status` | Batch preemption/cooldown live status | `model_manager` |
| GET | `/ocabra/stats/my` | Own user stats | `user` |
| GET | `/ocabra/stats/my-group` | Own group stats | `user` |
| GET | `/ocabra/stats/by-api-key` | Stats aggregated by API key | `model_manager` |
| GET | `/ocabra/stats/user/{identifier}/detail` | Detailed stats for a user | `model_manager` |
| GET | `/ocabra/stats/federation` | Federation statistics | `model_manager` |
| GET | `/ocabra/stats/routing` | Router redirect distribution | `user` |
| GET | `/ocabra/stats/server-power` | Current server power readings | `user` |
| GET | `/ocabra/stats/by-agent` | Agent-aggregated statistics | `user` |
| GET | `/ocabra/stats/tool-calls` | Recent tool_call_stats rows | `user` |

## Agentes y MCP

Un agente se usa como modelo `agent/<slug>` en `/v1/chat/completions`, `/api/chat` y `/v1/realtime`.

- Sus herramientas (MCP y subagentes) se ejecutan en el servidor, y cada paso se sirve como una petición de chat normal: preset, defaults del perfil y turnos.
- Su modelo base puede ser un modelo o un router (`recomendado-*`), que elige destino en cada paso.
- Mientras espera a un subagente, el agente suelta su modelo: si el del subagente necesita la misma GPU, puede desalojarlo, y el siguiente paso lo recarga.
- Acceso: el grupo del agente, o un grupo con acceso a todos los modelos (`all`).
- Las `tools` de la petición se devuelven al cliente con su nombre y `finish_reason: "tool_calls"`.
- En streaming, las herramientas internas solo se ven con `X-Ocabra-Stream-Events: true` (eventos `ocabra.tool_*`).

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/agents` | List agents accessible to the caller | `user` |
| POST | `/ocabra/agents` | Create an agent | `model_manager` |
| GET | `/ocabra/agents/{slug}` | Retrieve an agent | `user` |
| PATCH | `/ocabra/agents/{slug}` | Update an agent | `model_manager` |
| DELETE | `/ocabra/agents/{slug}` | Delete an agent | `model_manager` |
| POST | `/ocabra/agents/{slug}/test` | Dry-run an agent | `model_manager` |
| GET | `/ocabra/mcp-servers` | List MCP servers | `model_manager` |
| POST | `/ocabra/mcp-servers` | Register a new MCP server | `model_manager` |
| GET | `/ocabra/mcp-servers/{server_id}` | Retrieve an MCP server | `model_manager` |
| PATCH | `/ocabra/mcp-servers/{server_id}` | Update an MCP server | `model_manager` |
| DELETE | `/ocabra/mcp-servers/{server_id}` | Delete an MCP server | `model_manager` |
| POST | `/ocabra/mcp-servers/{server_id}/refresh` | Refresh tools/list for an MCP server | `model_manager` |
| GET | `/ocabra/mcp-servers/{server_id}/tools` | List cached tools for an MCP server | `model_manager` |
| POST | `/ocabra/mcp-servers/{server_id}/test` | Test connectivity to an MCP server | `model_manager` |
| POST | `/ocabra/mcp-servers/test-config` | Test a candidate MCP server config without persisting it | `model_manager` |

## Configuración y actualización

`PATCH /ocabra/config` guarda en `server_config`, que se aplica en cada arranque y pisa `.env`.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/config` | Get server configuration | `system_admin` |
| PUT | `/ocabra/config/hf-token` | Set the Hugging Face token in memory only | `system_admin` |
| PATCH | `/ocabra/config` | Patch server configuration | `system_admin` |
| GET | `/ocabra/config/overrides` | Settings saved from the panel | `system_admin` |
| DELETE | `/ocabra/config/overrides/{key}` | Forget a setting saved from the panel | `system_admin` |
| GET | `/ocabra/system/update` | Version, newest release and update policy | `system_admin` |
| POST | `/ocabra/system/update/check` | Look for a new release now | `system_admin` |
| POST | `/ocabra/system/update/apply` | Update this node to a release | `system_admin` |
| PATCH | `/ocabra/system/update/policy` | Set this node's update policy | `system_admin` |

## Federación

`join-requests` (POST y su `status`) son públicas para que un nodo sin cuenta pueda pedir unirse; la aceptación es siempre manual o con invitación. `…/proxy/{path}` reenvía el panel de un peer.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/federation/heartbeat` | Federation heartbeat | `user` |
| GET | `/ocabra/federation/peers` | List federation peers | `user` |
| POST | `/ocabra/federation/peers` | Add federation peer | `system_admin` |
| PATCH | `/ocabra/federation/peers/{peer_id}` | Update federation peer | `system_admin` |
| POST | `/ocabra/federation/peers/{peer_id}/rotate-token` | Rotate tunnel token | `system_admin` |
| WS | `/ocabra/federation/tunnel` | Reverse tunnel endpoint: a tunnel-mode peer dials in and serves our requests | token del túnel |
| DELETE | `/ocabra/federation/peers/{peer_id}` | Remove federation peer | `system_admin` |
| POST | `/ocabra/federation/peers/{peer_id}/test` | Test peer connection | `system_admin` |
| POST | `/ocabra/federation/peers/{peer_id}/models/{model_id:path}/load` | Remote model load | `system_admin` |
| POST | `/ocabra/federation/peers/{peer_id}/models/{model_id:path}/unload` | Remote model unload | `system_admin` |
| POST | `/ocabra/federation/peers/{peer_id}/downloads` | Remote model download | `system_admin` |
| GET | `/ocabra/federation/peers/{peer_id}/downloads/{job_id}` | Remote download status | `system_admin` |
| GET | `/ocabra/federation/peers/{peer_id}/gpus` | Remote GPU monitoring | `system_admin` |
| GET | `/ocabra/federation/node` | This node's federation identity | `system_admin` |
| POST | `/ocabra/federation/join-requests` | Ask to join this node's federation | pública |
| GET | `/ocabra/federation/join-requests/{request_id}/status` | Join request status (for the requesting node) | pública |
| GET | `/ocabra/federation/join-requests` | List join requests | `system_admin` |
| POST | `/ocabra/federation/join-requests/{request_id}/accept` | Accept a join request | `system_admin` |
| POST | `/ocabra/federation/join-requests/{request_id}/deny` | Deny a join request | `system_admin` |
| GET | `/ocabra/federation/invites` | List invites | `system_admin` |
| POST | `/ocabra/federation/invites` | Create invite | `system_admin` |
| DELETE | `/ocabra/federation/invites/{invite_id}` | Revoke invite | `system_admin` |
| POST | `/ocabra/federation/join` | Join another node's federation | `system_admin` |
| POST | `/ocabra/federation/peers/{peer_id}/join-check` | Re-check a pending join request | `system_admin` |
| GET, POST, PUT, PATCH, DELETE | `/ocabra/federation/peers/{peer_id}/proxy/{path:path}` | Remote panel proxy | `system_admin` |
| GET | `/ocabra/federation/rules` | Node rules for peers in rules mode | `system_admin` |
| PUT | `/ocabra/federation/rules` | Set node rules for peers in rules mode | `system_admin` |
| GET | `/ocabra/federation/peers/{peer_id}/rules-usage` | What a peer in rules mode has used | `system_admin` |
| GET | `/ocabra/federation/strategies` | Per-model federation strategies | `model_manager` |
| PUT | `/ocabra/federation/strategies` | Set a model's federation strategy | `model_manager` |

## Nube (RunPod)

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| GET | `/ocabra/cloud/runpod` | RunPod configuration | `system_admin` |
| PUT | `/ocabra/cloud/runpod` | Update RunPod configuration | `system_admin` |
| GET | `/ocabra/cloud/runpod/gpu-types` | RunPod GPU catalog | `system_admin` |
| GET | `/ocabra/cloud/nodes` | Cloud nodes | `system_admin` |
| POST | `/ocabra/cloud/nodes` | Launch a cloud node | `system_admin` |
| POST | `/ocabra/cloud/requests` | Request a cloud node and retry until there is capacity | `system_admin` |
| GET | `/ocabra/cloud/requests` | List cloud node requests | `system_admin` |
| DELETE | `/ocabra/cloud/requests/{request_id}` | Remove a finished cloud node request | `system_admin` |
| POST | `/ocabra/cloud/requests/{request_id}/cancel` | Cancel a cloud node request | `system_admin` |
| DELETE | `/ocabra/cloud/nodes/{node_id}` | Terminate a cloud node | `system_admin` |
| POST | `/ocabra/cloud/nodes/{node_id}/update-image` | Restart a cloud node on another ocabra-node image | `system_admin` |
| POST | `/ocabra/cloud/orphans/{pod_id}/terminate` | Terminate an orphan pod | `system_admin` |
| GET | `/ocabra/cloud/replicable-models` | Models a cloud node can carry | `system_admin` |
| POST | `/ocabra/cloud/nodes/{node_id}/models` | Add models to a running cloud node | `system_admin` |
| GET | `/ocabra/cloud/recipes` | Models captured from earlier cloud nodes | `system_admin` |
| POST | `/ocabra/cloud/recipes` | Add a model for cloud nodes from Hugging Face or Ollama | `system_admin` |
| PATCH | `/ocabra/cloud/recipes/{recipe_id}` | Change a model recipe | `system_admin` |
| DELETE | `/ocabra/cloud/recipes/{recipe_id}` | Forget a model recipe | `system_admin` |
| GET | `/ocabra/cloud/volumes` | Network volumes | `system_admin` |
| GET | `/ocabra/cloud/datacenters` | Data centers for volumes | `system_admin` |
| POST | `/ocabra/cloud/volumes` | Create a network volume | `system_admin` |
| PATCH | `/ocabra/cloud/volumes/{volume_id}` | Grow a network volume | `system_admin` |
| DELETE | `/ocabra/cloud/volumes/{volume_id}` | Delete a network volume | `system_admin` |

## Eventos en tiempo real

WebSocket del panel: exige la cookie `ocabra_session` y mismo origen. Tipos de evento: `docs/CONTRACTS.md` §5.7.

| Método | Ruta | Qué hace | Acceso |
|---|---|---|---|
| WS | `/ocabra/ws` | Real-time event stream over WebSocket | cookie de sesión |
