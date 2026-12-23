# Configuración de oCabra

<!-- Generado por backend/scripts/gen_config_docs.py desde docs/config-reference.env y backend/ocabra/config_catalog.py. No lo edites a mano. -->

oCabra lee 457 variables, pero una instalación solo necesita las de la
primera lista, y `setup.sh` las escribe. Hay tres sitios donde se ajusta algo:

1. **`.env`, obligatorias**: secretos y datos del host. Las genera `setup.sh`.
2. **`.env`, de la instalación**: opcionales (proxy, puerto, tokens, imágenes
   publicadas). Están comentadas en `.env.example`.
3. **El panel**: lo que se guarda en Ajustes, Backends o Federación queda en la
   base de datos y **gana a `.env` en cada arranque**. Al final de Ajustes →
   General, «Ajustes cambiados desde el panel» lista esos valores y permite
   volver al original (el de `.env` o el por defecto). Poner una de estas
   variables en `.env` solo da el valor inicial.

El resto son ajustes finos con un valor por defecto pensado para casi todo el
mundo: se pueden añadir a `.env`, pero rara vez hace falta.

## Obligatorias (`.env`, las escribe `setup.sh`)

`JWT_SECRET`, `OCABRA_SECRETS_KEY`, `REDIS_PASSWORD`, `POSTGRES_PASSWORD`, `GATEWAY_SERVICE_TOKEN`, `POSTGRES_USER`, `POSTGRES_DB`, `DATABASE_URL`, `AI_MODELS_ROOT`, `OCABRA_UID`, `OCABRA_GID`, `OCABRA_ADMIN_USER`, `OCABRA_ADMIN_PASS`

## De la instalación (`.env`, opcionales)

`HF_TOKEN`, `OCABRA_HTTP_PORT`, `PUBLIC_URL`, `USE_HTTPS`, `AUTH_COOKIE_DOMAIN`, `CADDY_TRUSTED_PROXIES`, `OLLAMA_BIND`, `SERVICES_PORTAL_PORT`, `ACESTEP_ROOT`, `OCABRA_API_IMAGE`, `OCABRA_FRONTEND_IMAGE`, `OCABRA_HW_MONITOR_IMAGE`, `BACKEND_OCI_TOKEN`, `THERMAL_CAP_ENABLED`, `COMPOSE_FILE`, `COMPOSE_PROFILES`, `OIDC_ENABLED`, `OIDC_ISSUER`, `OIDC_CLIENT_ID`, `OIDC_CLIENT_SECRET`, `OIDC_REDIRECT_URI`, `OIDC_BUTTON_LABEL`, `OIDC_AUTO_CREATE`, `OIDC_LINK_BY`, `OIDC_GROUPS_CLAIM`, `OIDC_REQUIRED_GROUPS`, `OIDC_DENIED_GROUPS`, `OIDC_SYNC_ROLE`, `OIDC_ROLES_CLAIM`, `OIDC_ADMIN_ROLES`, `OIDC_MODEL_MANAGER_ROLES`, `OIDC_EXCHANGE_AUDIENCE`, `OIDC_EXCHANGE_ALLOWED_CLIENTS`

## Se cambian en el panel

- **Ajustes → General**: `IDLE_TIMEOUT_SECONDS`, `DEFAULT_REASONING_EFFORT`, `ENERGY_COST_EUR_KWH`, `LOG_LEVEL`, `REALTIME_DEFAULT_STT_MODEL`, `REALTIME_DEFAULT_TTS_MODEL`, `REALTIME_DEFAULT_REASONING_EFFORT`, `REALTIME_DEFAULT_THINKING_AUDIO`, `REALTIME_THINKING_PHRASES`, `REALTIME_THINKING_PHRASE_INTERVAL_S`, `REALTIME_ANSWER_CUE`, `REALTIME_DEFAULT_TTS_CACHE`, `REALTIME_DEFAULT_TTS_SPEED`, `REALTIME_THINKING_SOUND`, `REALTIME_ERROR_CUE`, `REALTIME_THINKING_MIN_WAIT_S`, `REALTIME_THINKING_DUCK_DB`, `REALTIME_THINKING_PHRASE_GAIN_DB`, `REALTIME_STATUS_PHRASES_ENABLED`, `REALTIME_STATUS_PHRASES`, `REQUIRE_API_KEY_OPENAI`, `REQUIRE_API_KEY_OLLAMA`, `NEW_USER_GROUP_NAMES`, `PRIVACY_MODE`, `OPENAI_FILES_RETENTION_HOURS`, `SELF_UPDATE_POLICY`, `SELF_UPDATE_IDLE_MINUTES`
- **Ajustes → GPUs**: `DEFAULT_GPU_INDEX`, `IDLE_EVICTION_CHECK_INTERVAL_SECONDS`, `MAX_INFLIGHT_PER_MODEL`, `MAX_TEMPERATURE_C`, `VRAM_BUFFER_MB`, `VRAM_PRESSURE_THRESHOLD_PCT`, `EVICTION_FOLLOWUP_GRACE_S`, `EVICTION_FOLLOWUP_MAX_CHAIN_S`, `MODEL_LOAD_WAIT_TIMEOUT_S`, `PIN_RELOAD_POLL_INTERVAL_S`, `PRESSURE_EVICTION_DRAIN_TIMEOUT_S`, `GPU_THROTTLE_ENABLED`, `GPU_THROTTLE_POWER_REDUCTION_PCT`, `GPU_THROTTLE_COOLDOWN_S`, `GPU_THROTTLE_RECOVERY_MARGIN_C`, `LLAMA_CPP_MULTI_GPU_RESERVE_MB`, `LLAMA_CPP_RETURN_TO_INITIAL_SECONDS`
- **Ajustes → Almacenamiento**: `DOWNLOAD_DIR`
- **Ajustes → Generación**: `GENERATION_GPU_UTIL_THRESHOLD_PCT`, `COMFYUI_IDLE_UNLOAD_SECONDS`, `COMFYUI_GENERATION_GRACE_PERIOD_S`, `COMFYUI_PREFERRED_GPU`, `A1111_IDLE_UNLOAD_SECONDS`, `A1111_GENERATION_GRACE_PERIOD_S`, `A1111_PREFERRED_GPU`, `TRELLIS2_IDLE_UNLOAD_SECONDS`, `TRELLIS2_GENERATION_GRACE_PERIOD_S`, `TRELLIS2_PREFERRED_GPU`, `ACESTEP_IDLE_UNLOAD_SECONDS`, `ACESTEP_GENERATION_GRACE_PERIOD_S`, `ACESTEP_PREFERRED_GPU`, `UNSLOTH_IDLE_UNLOAD_SECONDS`, `UNSLOTH_GENERATION_GRACE_PERIOD_S`, `UNSLOTH_PREFERRED_GPU`
- **Ajustes → Routing**: `ROUTING_ENABLED`, `ROUTER_CONFIDENCE_FLOOR`, `MAX_DRAIN_TIMEOUT_S`
- **Ajustes → Prioridades**: `REALTIME_PRIORITY_ENABLED`, `REALTIME_SLOT_RESERVATION`, `REALTIME_TURN_RESERVATION_MAX_S`, `PRIORITY_INTERACTIVE_MAX_WAIT_S`, `BACKGROUND_QUEUE_MAX_WAIT_S`, `SESSION_PAUSE_THRESHOLD_S`, `SESSION_MAX_IDLE_S`, `BATCH_PRIORITY_ENABLED`, `BATCH_PREEMPT_MODE`, `BATCH_PREEMPT_MIN_ELAPSED_S`, `BATCH_PREEMPT_GRACE_S`, `BATCH_FREE_SLOTS_PCT`, `BATCH_RESUME_COOLDOWN_SLOTS_S`, `BATCH_RESUME_COOLDOWN_EVICTION_S`, `BATCH_INTER_JOB_COOLDOWN_S`
- **Backends (tarjeta del backend)**: `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_NUM_SEQS`, `VLLM_MAX_NUM_BATCHED_TOKENS`, `VLLM_ENABLE_PREFIX_CACHING`, `VLLM_ENFORCE_EAGER`, `SGLANG_MEM_FRACTION_STATIC`, `SGLANG_CONTEXT_LENGTH`, `SGLANG_DISABLE_RADIX_CACHE`, `LLAMA_CPP_GPU_LAYERS`, `LLAMA_CPP_CTX_SIZE`, `LLAMA_CPP_FLASH_ATTN`, `BITNET_GPU_LAYERS`, `BITNET_CTX_SIZE`, `BITNET_FLASH_ATTN`, `DIFFUSERS_TORCH_DTYPE`, `DIFFUSERS_OFFLOAD_MODE`, `DIFFUSERS_ENABLE_TORCH_COMPILE`, `DIFFUSERS_ENABLE_XFORMERS`, `DIFFUSERS_ALLOW_TF32`, `TENSORRT_LLM_ENABLED`, `TENSORRT_LLM_MAX_BATCH_SIZE`, `TENSORRT_LLM_CONTEXT_LENGTH`, `WHISPER_STARTUP_TIMEOUT_S`, `OPENAI_AUDIO_MAX_PART_SIZE_MB`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_CONTEXT`, `OLLAMA_ENABLED`
- **Federación**: `FEDERATION_ENABLED`, `FEDERATION_NODE_NAME`, `FEDERATION_ACCEPT_JOIN_REQUESTS`
- **PATCH /ocabra/config (sin control en el panel)**: `INFERENCE_REQUEST_TIMEOUT_SECONDS`, `VLLM_LIMIT_MM_PER_PROMPT_IMAGE`

## Referencia completa

### Secretos — setup.sh genera los vacíos. No los subas a git ni los pierdas.

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `JWT_SECRET` | — | .env (lo escribe setup.sh) | Firma de las sesiones del panel. Vacío = uno aleatorio en cada arranque (se cierran todas las sesiones al reiniciar). |
| `OCABRA_SECRETS_KEY` | — | .env (lo escribe setup.sh) | Cifra los secretos guardados en la BD (claves de federación, auth y env de los MCP). Solo vive aquí, nunca en la BD; al arrancar se recifra lo que estuviera con la clave antigua (derivada de JWT_SECRET). Sin ella esos secretos no se pueden leer. |
| `REDIS_PASSWORD` | — | .env (lo escribe setup.sh) | Contraseña de Redis. Con ella, docker-compose.yml construye el REDIS_URL de la api y de hw-monitor; vacía, Redis queda abierto en la red de compose. |
| `POSTGRES_PASSWORD` | — | .env (lo escribe setup.sh) | Contraseña de Postgres. Vacía = "ocabra" (valor por defecto de compose). |
| `GATEWAY_SERVICE_TOKEN` | — | .env (lo escribe setup.sh) | Token compartido gateway → api para las llamadas internas de los servicios. |
| `HF_TOKEN` | — | .env (de la instalación) | Token de Hugging Face (modelos gated/privados). |
| `OCABRA_ADMIN_USER` | `ocabra` | .env (lo escribe setup.sh) | Administrador inicial (setup.sh los pregunta la primera vez). Solo se usan para crear el usuario si la BD no tiene ninguno. |
| `OCABRA_ADMIN_PASS` | `ocabra` | .env (lo escribe setup.sh) | Administrador inicial (setup.sh los pregunta la primera vez). Solo se usan para crear el usuario si la BD no tiene ninguno. |

### Base de datos y Redis

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `POSTGRES_USER` | `ocabra` | .env (lo escribe setup.sh) |  |
| `POSTGRES_DB` | `ocabra` | .env (lo escribe setup.sh) |  |
| `DATABASE_URL` | — | .env (lo escribe setup.sh) | setup.sh la escribe a partir de POSTGRES_* (con la contraseña codificada). Vacía = postgresql+asyncpg://ocabra:ocabra@postgres:5432/ocabra. |
| `REDIS_URL` | `redis://redis:6379/0` | .env (avanzado; casi nunca hace falta) | La api y hw-monitor reciben REDIS_URL de docker-compose.yml (con REDIS_PASSWORD); esta línea solo vale fuera de compose. |

### Rutas del host y usuario

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `AI_MODELS_ROOT` | `./data/ai-models` | .env (lo escribe setup.sh) | Raíz de modelos en el host: <raíz>/ocabra/models, <raíz>/ocabra/hf_cache y <raíz>/ollama. Por defecto dentro de la instalación; en otro disco si hace falta (el hub: /docker/ai-models). setup.sh la pregunta en la primera instalación (o la toma de OCABRA_MODELS_ROOT) y la escribe como ruta absoluta. |
| `ACESTEP_ROOT` | `./data/ACE-Step-1.5` | .env (de la instalación) | Checkout y pesos de ACE-Step (backend acestep y servicio opcional). Por defecto dentro de la instalación; setup.sh la escribe como ruta absoluta. |
| `OCABRA_UID` | `1000` | .env (lo escribe setup.sh) | uid/gid con los que corre la api (no es root): deben ser los dueños de data/ y de AI_MODELS_ROOT. setup.sh pone los del usuario que lo ejecuta. Para pasar una instalación antigua: backend/scripts/chown-api-data.sh. |
| `OCABRA_GID` | `1000` | .env (lo escribe setup.sh) | uid/gid con los que corre la api (no es root): deben ser los dueños de data/ y de AI_MODELS_ROOT. setup.sh pone los del usuario que lo ejecuta. Para pasar una instalación antigua: backend/scripts/chown-api-data.sh. |
| `FRONTEND_UID` | `1000` | .env (avanzado; casi nunca hace falta) | uid/gid del contenedor del frontend. |
| `FRONTEND_GID` | `1000` | .env (avanzado; casi nunca hace falta) | uid/gid del contenedor del frontend. |
| `MODELS_DIR` | `/data/models` | .env (avanzado; casi nunca hace falta) | Rutas dentro del contenedor. docker-compose.yml fija MODELS_DIR y HF_CACHE_DIR a estos valores (montados desde AI_MODELS_ROOT); cambiarlas aquí no tiene efecto con compose. |
| `HF_CACHE_DIR` | `/data/hf_cache` | .env (avanzado; casi nunca hace falta) | Rutas dentro del contenedor. docker-compose.yml fija MODELS_DIR y HF_CACHE_DIR a estos valores (montados desde AI_MODELS_ROOT); cambiarlas aquí no tiene efecto con compose. |
| `DOWNLOAD_DIR` | — | Ajustes → Almacenamiento | Destino de las descargas. Vacío = {MODELS_DIR}/downloads. |
| `OPENAI_FILES_DIR` | `/data/openai_files` | .env (avanzado; casi nunca hace falta) | Ficheros de /v1/files y Batches, e imágenes generadas (response_format=url). |
| `IMAGE_OUTPUTS_DIR` | `/data/image_outputs` | .env (avanzado; casi nunca hace falta) | Ficheros de /v1/files y Batches, e imágenes generadas (response_format=url). |

### Imágenes publicadas y actualización automática

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `OCABRA_API_IMAGE` | `ocabra-api:slim` | .env (de la instalación) | Sin definir, el stack construye y usa sus propias imágenes (los valores de abajo) y la actualización solo avisa. setup.sh las fija solo cuando el checkout está en una versión publicada (o con --images). Para usarlas, ponlas a ghcr.io/successbyfailure/ocabra-api:X.Y.Z y ghcr.io/successbyfailure/ocabra-frontend:X.Y.Z: el nodo se actualiza según SELF_UPDATE_POLICY (el actualizador reescribe estas dos líneas). |
| `OCABRA_FRONTEND_IMAGE` | `ocabra-frontend:latest` | .env (de la instalación) | Sin definir, el stack construye y usa sus propias imágenes (los valores de abajo) y la actualización solo avisa. setup.sh las fija solo cuando el checkout está en una versión publicada (o con --images). Para usarlas, ponlas a ghcr.io/successbyfailure/ocabra-api:X.Y.Z y ghcr.io/successbyfailure/ocabra-frontend:X.Y.Z: el nodo se actualiza según SELF_UPDATE_POLICY (el actualizador reescribe estas dos líneas). |
| `OCABRA_HW_MONITOR_IMAGE` | `ocabra-hw-monitor:latest` | .env (de la instalación) | Imagen publicada de hw-monitor (desde 0.162.0); el actualizador la mueve junto a las otras dos cuando está definida. |
| `COMPOSE_FILE` | — | .env (de la instalación) | Instalación sin GPU NVIDIA (setup.sh --cpu): añade docker-compose.cpu.yml, que quita las peticiones de GPU; con GPU AMD (setup.sh --amd) además docker-compose.amd.yml, que da /dev/dri a la api, y docker-compose.rocm.yml (/dev/kfd, para la build ROCm de llama.cpp) si el host lo tiene. La lee docker compose (y docker-agent). |
| `OCABRA_RENDER_GID` | — | .env (avanzado; casi nunca hace falta) | Instalación AMD: grupos del host dueños de /dev/dri/renderD* y de video (o de /dev/kfd, para ROCm), con los que la api abre la GPU (corre como OCABRA_UID, no root). Los escribe setup.sh y tienen que ser distintos; sin ellos la api usa OCABRA_GID y el grupo video del contenedor, y Vulkan no ve la tarjeta. |
| `OCABRA_VIDEO_GID` | — | .env (avanzado; casi nunca hace falta) | Instalación AMD: grupos del host dueños de /dev/dri/renderD* y de video (o de /dev/kfd, para ROCm), con los que la api abre la GPU (corre como OCABRA_UID, no root). Los escribe setup.sh y tienen que ser distintos; sin ellos la api usa OCABRA_GID y el grupo video del contenedor, y Vulkan no ve la tarjeta. |
| `SELF_UPDATE_POLICY` | `notify` | Ajustes → General | off \| notify (avisa, se aplica a petición) \| auto (se aplica en reposo). |
| `SELF_UPDATE_IDLE_MINUTES` | `10` | Ajustes → General | Minutos sin peticiones antes de aplicar una actualización en modo auto. |
| `SELF_UPDATE_CHECK_INTERVAL_S` | `3600` | .env (avanzado; casi nunca hace falta) | Minutos sin peticiones antes de aplicar una actualización en modo auto. |
| `SELF_UPDATE_IMAGE_REPO` | `ghcr.io/successbyfailure` | .env (avanzado; casi nunca hace falta) | Prefijo de las imágenes ocabra-api / ocabra-frontend publicadas. |

### Backends de inferencia (instalación)

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `BACKENDS_DIR` | `/data/backends` | .env (avanzado; casi nunca hace falta) | Cada backend se instala aparte (Ajustes → Backends) en un subdirectorio de BACKENDS_DIR (volumen backends_data): descargándolo ya construido del registro OCI o compilándolo desde el código fuente. |
| `BACKEND_OCI_REPOSITORY` | `ghcr.io/successbyfailure/ocabra-backends` | .env (avanzado; casi nunca hace falta) | Repositorio OCI con un tag por backend. Vacío = solo instalación desde fuente. |
| `INITIAL_BACKENDS` | `["llamacpp_mks"]` | .env (avanzado; casi nunca hace falta) | Backends que se instalan solos en el primer arranque de una instalación nueva (ninguno instalado aún), en segundo plano. [] = ninguno. |
| `BACKEND_OCI_TOKEN` | — | .env (de la instalación) | Token de lectura si ese repositorio es privado (un token de GitHub con read:packages). Vacío = repositorio público; si es privado y falta, la instalación en modo auto cae a compilar desde fuente. |
| `BACKENDS_FAT_IMAGE` | `true` | .env (avanzado; casi nunca hace falta) | true en la imagen "fat" (todo preinstalado): los backends sin metadata.json cuentan como integrados. La imagen slim (la de por defecto) ya lo fija a false en su Dockerfile. |

### Red, acceso público y registro

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `LOG_LEVEL` | `INFO` | Ajustes → General |  |
| `OCABRA_ENV` | `development` | .env (avanzado; casi nunca hace falta) | production = logs en JSON (una línea por evento); cualquier otro valor, en consola con colores. |
| `PUBLIC_URL` | — | .env (de la instalación) | URL pública de la api (la que ve el cliente), para enlaces absolutos como /v1/images/generations con response_format=url. Vacío = se deduce de la petición (solo funciona si el proxy reenvía X-Forwarded-* y uvicorn lo cree). |
| `USE_HTTPS` | `false` | .env (de la instalación) | true si el panel se sirve por HTTPS (cookies de sesión con Secure). |
| `AUTH_COOKIE_DOMAIN` | — | .env (de la instalación) | Dominio de la cookie de sesión para compartir login entre el panel y los portales de servicios en subdominios (p. ej. .example.com). Vacío = solo el host. |
| `OCABRA_HTTP_PORT` | `8484` | .env (de la instalación) | Puerto del host del panel y la api (Caddy). setup.sh lo usa para la comprobación de salud. |
| `SERVICES_PORTAL_PORT` | `8485` | .env (de la instalación) | Puerto adicional del host en el que Caddy sirve el portal de servicios. |
| `CADDY_TRUSTED_PROXIES` | `127.0.0.1/32` | .env (de la instalación) | Proxies inversos delante de Caddy cuyo X-Forwarded-For se cree (CIDR, separados por espacios; p. ej. 10.0.8.5/32). Sin ponerlo, cada petición parece venir del proxy (IPs de cliente falsas en las estadísticas). |
| `OLLAMA_BIND` | `127.0.0.1` | .env (de la instalación) | Interfaz del host donde se publica el puerto 7869 de Ollama. Ollama no tiene autenticación y oCabra no necesita el puerto (usa la red de compose); 0.0.0.0 lo abre a toda la red. |

### Autenticación y control de acceso

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `REQUIRE_API_KEY_OPENAI` | `true` | Ajustes → General | Exigir API key en /v1/* (OpenAI) y /api/* (Ollama). |
| `REQUIRE_API_KEY_OLLAMA` | `true` | Ajustes → General | Exigir API key en /v1/* (OpenAI) y /api/* (Ollama). |
| `NEW_USER_GROUP_NAMES` | `["default","Makers"]` | Ajustes → General | Grupos que se asignan a los usuarios nuevos (array JSON). |
| `JWT_TTL_HOURS` | `24` | .env (avanzado; casi nunca hace falta) | Duración de la sesión del panel, normal y con "recordarme". |
| `JWT_REMEMBER_DAYS` | `30` | .env (avanzado; casi nunca hace falta) | Duración de la sesión del panel, normal y con "recordarme". |
| `MEDIA_URL_ALLOW_PRIVATE` | `false` | .env (avanzado; casi nunca hace falta) | URLs de imagen/vídeo/audio en los chats: las direcciones privadas se rechazan salvo que se permitan aquí (hosts o CIDR, separados por comas). |
| `MEDIA_URL_ALLOWED_HOSTS` | — | .env (avanzado; casi nunca hace falta) | URLs de imagen/vídeo/audio en los chats: las direcciones privadas se rechazan salvo que se permitan aquí (hosts o CIDR, separados por comas). |
| `LEGACY_MODEL_ID_FALLBACK` | `true` | .env (avanzado; casi nunca hace falta) | Si es true, un model_id canónico (con '/') se resuelve a su perfil por defecto con aviso de obsolescencia; false = solo profile_id (404 si no). |
| `MCP_STDIO_ALLOWED` | `true` | .env (avanzado; casi nunca hace falta) | false = no se pueden crear servidores MCP con transporte stdio, ni siquiera un administrador. |

### Login con OIDC (Keycloak…), opcional

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `OIDC_ENABLED` | `false` | .env (de la instalación) | El panel ofrece «Entrar con …» junto al formulario de contraseña (las dos formas siguen activas). La primera vez que alguien entra, su cuenta de oCabra se vincula («migra») por usuario y email o solo por usuario; si no tiene, se crea. |
| `OIDC_ISSUER` | — | .env (de la instalación) | Emisor tal cual aparece en el «iss» de los tokens (Keycloak: https://sso.example.org/realms/<reino>). |
| `OIDC_CLIENT_ID` | `ocabra` | .env (de la instalación) | Cliente del panel en el proveedor. Sin secreto = cliente público (solo PKCE). |
| `OIDC_CLIENT_SECRET` | — | .env (de la instalación) | Cliente del panel en el proveedor. Sin secreto = cliente público (solo PKCE). |
| `OIDC_SCOPES` | `openid profile email` | .env (avanzado; casi nunca hace falta) | Cliente del panel en el proveedor. Sin secreto = cliente público (solo PKCE). |
| `OIDC_REDIRECT_URI` | — | .env (de la instalación) | URL de vuelta registrada en el proveedor. Vacío = PUBLIC_URL (o el host de la petición) + /ocabra/auth/oidc/callback. |
| `OIDC_BUTTON_LABEL` | `Entrar con Keycloak` | .env (de la instalación) | URL de vuelta registrada en el proveedor. Vacío = PUBLIC_URL (o el host de la petición) + /ocabra/auth/oidc/callback. |
| `OIDC_AUTO_CREATE` | `true` | .env (de la instalación) | Crear el usuario en su primer login si no tiene cuenta. |
| `OIDC_LINK_BY` | `email+username` | .env (de la instalación) | Vinculación automática de cuentas existentes: email+username (usuario = preferred_username Y mismo email, verificado o no; si el usuario del proveedor es el email, basta el email verificado), username o none. Si coincide a medias, la persona la vincula desde el panel. |
| `OIDC_GROUPS_CLAIM` | `groups` | .env (de la instalación) | Acceso: grupos obligatorios y prohibidos en el claim de grupos (SSO de Makespace: members-active / members-suspended). Vacío = sin comprobar. |
| `OIDC_REQUIRED_GROUPS` | — | .env (de la instalación) | Acceso: grupos obligatorios y prohibidos en el claim de grupos (SSO de Makespace: members-active / members-suspended). Vacío = sin comprobar. |
| `OIDC_DENIED_GROUPS` | — | .env (de la instalación) | Acceso: grupos obligatorios y prohibidos en el claim de grupos (SSO de Makespace: members-active / members-suspended). Vacío = sin comprobar. |
| `OIDC_SYNC_ROLE` | `true` | .env (de la instalación) | El proveedor decide el rol en cada login (nunca degrada al último admin). |
| `OIDC_ROLES_CLAIM` | — | .env (de la instalación) | Claims con los nombres de rol (rutas con puntos, separadas por comas). Vacío = resource_access.<cliente>.roles (solo los roles de este cliente). |
| `OIDC_ADMIN_ROLES` | `system_admin` | .env (de la instalación) | Claims con los nombres de rol (rutas con puntos, separadas por comas). Vacío = resource_access.<cliente>.roles (solo los roles de este cliente). |
| `OIDC_MODEL_MANAGER_ROLES` | `model_manager` | .env (de la instalación) | Claims con los nombres de rol (rutas con puntos, separadas por comas). Vacío = resource_access.<cliente>.roles (solo los roles de este cliente). |
| `OIDC_EXCHANGE_AUDIENCE` | `ocabra` | .env (de la instalación) | Intercambio de token (Fulcrum…): audiencia que debe llevar el access token para canjearlo por una API key. Vacío = desactivado. |
| `OIDC_EXCHANGE_ALLOWED_CLIENTS` | — | .env (de la instalación) | Clientes (azp) que pueden canjear, separados por comas. Vacío = cualquiera. |
| `OIDC_HTTP_TIMEOUT_SECONDS` | `10` | .env (avanzado; casi nunca hace falta) | Clientes (azp) que pueden canjear, separados por comas. Vacío = cualquiera. |

### Privacidad, ficheros y Batches

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `PRIVACY_MODE` | `functional` | Ajustes → General | functional (metadatos por petición y ficheros temporales que se limpian) \| zero_data (no se guarda nada). |
| `OPENAI_FILES_RETENTION_HOURS` | `168` | Ajustes → General | Horas tras terminar su batch (o tras subirse, si ninguno lo usa) antes de borrar un fichero de /v1/files. 0 = conservar. |
| `ACCESS_LOG_RETENTION_DAYS` | `90` | .env (avanzado; casi nunca hace falta) | Registro de accesos (Estadísticas → Accesos): usuario e IP real de cada acción del panel y del gateway de servicios (ComfyUI, A1111…). Días que se guarda; 0 = no registrar. En PRIVACY_MODE=zero_data se guarda sin IP. |
| `VIDEO_RETENTION_HOURS` | `24` | .env (avanzado; casi nunca hace falta) | /v1/videos: horas que se guarda un MP4 tras generarse (en OPENAI_FILES_DIR/videos), duración por defecto y tope en segundos, tamaño por defecto y tope de píxeles por fotograma (1280x704 cabe en 24 GB). |
| `VIDEO_DEFAULT_SECONDS` | `5` | .env (avanzado; casi nunca hace falta) | /v1/videos: horas que se guarda un MP4 tras generarse (en OPENAI_FILES_DIR/videos), duración por defecto y tope en segundos, tamaño por defecto y tope de píxeles por fotograma (1280x704 cabe en 24 GB). |
| `VIDEO_MAX_SECONDS` | `10` | .env (avanzado; casi nunca hace falta) | /v1/videos: horas que se guarda un MP4 tras generarse (en OPENAI_FILES_DIR/videos), duración por defecto y tope en segundos, tamaño por defecto y tope de píxeles por fotograma (1280x704 cabe en 24 GB). |
| `VIDEO_DEFAULT_SIZE` | `1280x704` | .env (avanzado; casi nunca hace falta) | /v1/videos: horas que se guarda un MP4 tras generarse (en OPENAI_FILES_DIR/videos), duración por defecto y tope en segundos, tamaño por defecto y tope de píxeles por fotograma (1280x704 cabe en 24 GB). |
| `VIDEO_MAX_PIXELS` | `1048576` | .env (avanzado; casi nunca hace falta) | /v1/videos: horas que se guarda un MP4 tras generarse (en OPENAI_FILES_DIR/videos), duración por defecto y tope en segundos, tamaño por defecto y tope de píxeles por fotograma (1280x704 cabe en 24 GB). |
| `MEDIA_JOB_RETENTION_HOURS` | `24` | .env (avanzado; casi nunca hace falta) | Horas que se guardan los resultados de los trabajos del Playground con historial (/ocabra/jobs: música, 3D, escalado). |
| `VIDEO_MAX_IMAGE_MB` | `20` | .env (avanzado; casi nunca hace falta) | Tope de cada imagen de entrada (input_reference / last_frame), en MB. |
| `BATCH_MAX_REQUESTS` | `50000` | .env (avanzado; casi nunca hace falta) | Peticiones por batch (más → 400 batch_too_large). |
| `BATCH_MAX_CONCURRENCY` | `4` | .env (avanzado; casi nunca hace falta) | Peticiones simultáneas por batch. |
| `BATCH_REQUEST_TIMEOUT_SECONDS` | `960` | .env (avanzado; casi nunca hace falta) | Timeout por línea de batch (se mantiene por encima del de inferencia). |
| `BATCH_POLL_INTERVAL_SECONDS` | `5` | .env (avanzado; casi nunca hace falta) | Timeout por línea de batch (se mantiene por encima del de inferencia). |
| `REALTIME_PRIORITY_ENABLED` | `true` | Ajustes → Prioridades | Prioridades de la reja de reparto (panel: Ajustes → Prioridades). Orden: Realtime (voz y los pasos de su agente) > peticiones normales > batches y claves background. Nunca se interrumpe lo que ya genera: solo decide quién entra en el siguiente hueco. |
| `REALTIME_SLOT_RESERVATION` | `turn` | Ajustes → Prioridades | Hueco guardado para la próxima respuesta de una sesión de voz: off \| turn (se pide al empezar a hablar la persona y se devuelve si el turno sale vacío o pasan REALTIME_TURN_RESERVATION_MAX_S) \| connected (mientras la sesión esté abierta; nunca en un worker de un solo hueco). |
| `REALTIME_TURN_RESERVATION_MAX_S` | `20.0` | Ajustes → Prioridades | Hueco guardado para la próxima respuesta de una sesión de voz: off \| turn (se pide al empezar a hablar la persona y se devuelve si el turno sale vacío o pasan REALTIME_TURN_RESERVATION_MAX_S) \| connected (mientras la sesión esté abierta; nunca en un worker de un solo hueco). |
| `PRIORITY_INTERACTIVE_MAX_WAIT_S` | `30.0` | Ajustes → Prioridades | Una petición normal que espera más que esto sube al nivel de Realtime (para que la voz no la deje esperando sin límite). 0 = nunca. |
| `BACKGROUND_QUEUE_MAX_WAIT_S` | `60.0` | Ajustes → Prioridades | Claves de fondo: si hay tráfico normal usando su modelo o su GPU, esperan en la cola cuando se prevé que les toque antes de esto (segundos); si no, 503 background_waiting con Retry-After. 0 = no esperar nunca. Sin más tráfico, una petición de fondo se atiende y carga como una normal. |
| `BATCH_PRIORITY_ENABLED` | `true` | Ajustes → Prioridades | Prioridad de lo interactivo sobre los batches. false = FIFO sin desalojo. |
| `BATCH_PREEMPT_MODE` | `conditional` | Ajustes → Prioridades | never \| instant \| conditional: qué hacer con una petición de batch en curso cuando una interactiva necesita su hueco y no hay ninguno libre. |
| `BATCH_PREEMPT_MIN_ELAPSED_S` | `300.0` | Ajustes → Prioridades | conditional: solo se deja terminar a lo que ya lleva este tiempo... |
| `BATCH_PREEMPT_GRACE_S` | `10.0` | Ajustes → Prioridades | ...y le queda menos que esto según el estimador. |
| `BATCH_FREE_SLOTS_PCT` | `1.0` | Ajustes → Prioridades | Fracción de los huecos ocupados por batches que se libera (1.0 = todos). |
| `BATCH_RESUME_COOLDOWN_SLOTS_S` | `120.0` | Ajustes → Prioridades | Pausa de los batches en un worker tras cancelarles un hueco / tras expulsar el modelo por prioridad interactiva. |
| `BATCH_RESUME_COOLDOWN_EVICTION_S` | `300.0` | Ajustes → Prioridades | Pausa de los batches en un worker tras cancelarles un hueco / tras expulsar el modelo por prioridad interactiva. |
| `BATCH_INTER_JOB_COOLDOWN_S` | `0.0` | Ajustes → Prioridades | Pausa entre un batch que termina y el siguiente. 0 = seguidos. |
| `BENCHMARK_DIR` | `/data/benchmarks` | .env (avanzado; casi nunca hace falta) | Benchmarks de aplicaciones (UI /ocabra/benchmarks). El workspace conserva checkouts, resultados parciales y logs para poder pausar y reanudar. |
| `BENCHMARK_BASE_URL` | `http://127.0.0.1:8000` | .env (avanzado; casi nunca hace falta) | Benchmarks de aplicaciones (UI /ocabra/benchmarks). El workspace conserva checkouts, resultados parciales y logs para poder pausar y reanudar. |
| `BENCHMARK_EXTERNAL_CHAT_URL` | — | .env (avanzado; casi nunca hace falta) | Optional external benchmark provider: full OpenAI-compatible endpoint, e.g. https://provider.example/v1/chat/completions. |
| `BENCHMARK_EXTERNAL_API_KEY` | — | .env (avanzado; casi nunca hace falta) | Optional external benchmark provider: full OpenAI-compatible endpoint, e.g. https://provider.example/v1/chat/completions. |
| `BENCHMARK_POLL_INTERVAL_S` | `1.0` | .env (avanzado; casi nunca hace falta) | Optional external benchmark provider: full OpenAI-compatible endpoint, e.g. https://provider.example/v1/chat/completions. |
| `BENCHMARK_PROVIDER_PARALLEL_MODELS` | `2` | .env (avanzado; casi nunca hace falta) | Modelos de pruebas independientes que pueden medirse simultáneamente por proveedor API. |
| `BENCHMARK_QUIET_PERIOD_S` | `30.0` | .env (avanzado; casi nunca hace falta) | Segundos sin tráfico interactivo antes de reanudar automáticamente. |
| `BENCHMARK_DIAGNOSIS_RETENTION_DAYS` | `30` | .env (avanzado; casi nunca hace falta) | Días que se guardan los diagnósticos de fallos terminados (0 = siempre). |
| `BENCHMARK_GIT_TOKEN` | — | .env (avanzado; casi nunca hace falta) | Token de solo lectura si algún repositorio de datasets es privado. |
| `BENCHMARK_CORRALA_DATABASE_URL` | — | .env (avanzado; casi nunca hace falta) | Corrala resetea por completo esta base. Vacío crea <DATABASE_URL>_bench. |
| `OPENAI_AUDIO_MAX_PART_SIZE_MB` | `256` | Backends (tarjeta del backend) | Tamaño máximo por parte multipart en /v1/audio/transcriptions (1–2048) y en /v1/images/edits y /v1/images/upscale (1–512), en MB. Fuera de rango, la api no arranca. |
| `OPENAI_IMAGE_MAX_PART_SIZE_MB` | `25` | .env (avanzado; casi nunca hace falta) | Tamaño máximo por parte multipart en /v1/audio/transcriptions (1–2048) y en /v1/images/edits y /v1/images/upscale (1–512), en MB. Fuera de rango, la api no arranca. |
| `VIDEO_UPSCALE_MAX_UPLOAD_MB` | `512` | .env (avanzado; casi nunca hace falta) | Tamaño máximo del segmento de vídeo subido a /ocabra/video/upscale (MB). |
| `IMAGE_URL_TTL_SECONDS` | `3600` | .env (avanzado; casi nunca hace falta) | Segundos antes de borrar una imagen generada con response_format=url. |

### Descargas

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `DOWNLOAD_MIN_FREE_GB` | `30` | .env (avanzado; casi nunca hace falta) | Espacio libre mínimo (GB) en MODELS_DIR para empezar una descarga. |
| `DOWNLOAD_JOB_RETENTION_COMPLETED_S` | `3600` | .env (avanzado; casi nunca hace falta) | Cuánto se guardan los trabajos de descarga terminados / fallidos o cancelados, y cada cuánto se limpian. |
| `DOWNLOAD_JOB_RETENTION_FAILED_S` | `86400` | .env (avanzado; casi nunca hace falta) | Cuánto se guardan los trabajos de descarga terminados / fallidos o cancelados, y cada cuánto se limpian. |
| `DOWNLOAD_JOB_CLEANUP_POLL_INTERVAL_S` | `900` | .env (avanzado; casi nunca hace falta) | Cuánto se guardan los trabajos de descarga terminados / fallidos o cancelados, y cada cuánto se limpian. |
| `DOWNLOAD_WORKERS` | `1` | .env (avanzado; casi nunca hace falta) | Descargas simultáneas por nodo. El hub usa una y los pods de benchmark multimodelo, dos. |

### GPUs, VRAM y colocación

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `DEFAULT_GPU_INDEX` | `1` | Ajustes → GPUs | GPU por defecto (índice NVML, en orden PCI). setup.sh pone la de más VRAM; si el índice no existe en esta máquina, la api usa la de más VRAM. |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | .env (avanzado; casi nunca hace falta) | Orden PCI para que los índices CUDA coincidan con los de NVML. |
| `WORKER_PORT_RANGE_START` | `18000` | .env (avanzado; casi nunca hace falta) | Rango de puertos de los workers (todos los backends comparten uno solo). |
| `WORKER_PORT_RANGE_END` | `19000` | .env (avanzado; casi nunca hace falta) | Rango de puertos de los workers (todos los backends comparten uno solo). |
| `WORKER_LOG_DIR` | `/data/logs/workers` | .env (avanzado; casi nunca hace falta) | Carpeta persistente de logs de los workers (uno por worker). En el volumen de datos para que sobrevivan a recrear el contenedor; si no se puede crear o escribir, los backends caen a /tmp con un aviso. |
| `VRAM_BUFFER_MB` | `512` | Ajustes → GPUs | VRAM que se deja siempre libre por GPU (MB). |
| `VRAM_PRESSURE_THRESHOLD_PCT` | `20.0` | Ajustes → GPUs | % de VRAM LIBRE por debajo del cual una GPU queda fuera del primer pase de selección. No expulsa nada; con valores altos una GPU pequeña con un PIN dentro nunca cuenta como sana y su preferred_gpu se ignora. |
| `VRAM_EVICTION_THRESHOLD` | `0.96` | .env (avanzado; casi nunca hace falta) | Fracción de VRAM usada a partir de la cual el vigilante expulsa modelos LRU. Debe quedar por encima del gpu_memory_utilization más alto que uses. |
| `PREFERRED_GPU_REPLACEMENT_ENABLED` | `true` | .env (avanzado; casi nunca hace falta) | Devolver un modelo a su GPU preferida cuando esta queda libre (solo si está ocioso, no hay otra carga y cabe sin expulsar nada), con residencia mínima y enfriamiento para que no rebote. |
| `PREFERRED_GPU_REPLACEMENT_MIN_RESIDENCY_S` | `180` | .env (avanzado; casi nunca hace falta) | Devolver un modelo a su GPU preferida cuando esta queda libre (solo si está ocioso, no hay otra carga y cabe sin expulsar nada), con residencia mínima y enfriamiento para que no rebote. |
| `PREFERRED_GPU_REPLACEMENT_COOLDOWN_S` | `900` | .env (avanzado; casi nunca hace falta) | Devolver un modelo a su GPU preferida cuando esta queda libre (solo si está ocioso, no hay otra carga y cabe sin expulsar nada), con residencia mínima y enfriamiento para que no rebote. |
| `PRESSURE_EVICTION_DRAIN_TIMEOUT_S` | `60` | Ajustes → GPUs | Espera máxima a que terminen las peticiones antes de expulsar por presión, y tope absoluto de cualquier espera de drenaje. |
| `EVICTION_FRESH_LOAD_GRACE_S` | `15.0` | .env (avanzado; casi nunca hace falta) | Un modelo recién cargado no se expulsa hasta que le llegan las peticiones que esperaban su carga, o pasan estos segundos (antes, una carga en cola detrás lo expulsaba en ese hueco y sus peticiones fallaban). |
| `EVICTION_FOLLOWUP_GRACE_S` | `4.0` | Ajustes → GPUs | Si otro modelo espera la GPU, el cargado aguarda esto tras su última petición por si llega la siguiente (los agentes encadenan); 0 = sin gracia. |
| `EVICTION_FOLLOWUP_MAX_CHAIN_S` | `60.0` | Ajustes → GPUs | Tope de esa gracia desde que empieza el desalojo. |
| `MAX_DRAIN_TIMEOUT_S` | `600` | Ajustes → Routing | Tope de esa gracia desde que empieza el desalojo. |
| `GPU_STATS_EXPECTED_INTERVAL_S` | `90` | .env (avanzado; casi nunca hace falta) | Intervalo esperado entre muestras de gpu_stats de hw-monitor (para no contar huecos normales como caídas). Un poco por encima del real (60 s). |
| `STATS_RETENTION_ENABLED` | `false` | .env (avanzado; casi nunca hace falta) | Retención de estadísticas (stats/retention.py). Las tablas de stats solo crecían (nunca se borraba nada). La poda periódica viene DESACTIVADA a propósito: activarla en el primer arranque borraría meses de histórico sin que nadie haya visto el ajuste. Actívala desde Ajustes cuando los horizontes de abajo te cuadren. Edad máxima por tabla en días (0 = conservar siempre); request_stats se guarda mucho más que las muestras de alta frecuencia de gpu/server. La poda es por lotes, asíncrona y no bloqueante. |
| `STATS_RETENTION_REQUEST_STATS_DAYS` | `365` | .env (avanzado; casi nunca hace falta) | Retención de estadísticas (stats/retention.py). Las tablas de stats solo crecían (nunca se borraba nada). La poda periódica viene DESACTIVADA a propósito: activarla en el primer arranque borraría meses de histórico sin que nadie haya visto el ajuste. Actívala desde Ajustes cuando los horizontes de abajo te cuadren. Edad máxima por tabla en días (0 = conservar siempre); request_stats se guarda mucho más que las muestras de alta frecuencia de gpu/server. La poda es por lotes, asíncrona y no bloqueante. |
| `STATS_RETENTION_GPU_STATS_DAYS` | `90` | .env (avanzado; casi nunca hace falta) | Retención de estadísticas (stats/retention.py). Las tablas de stats solo crecían (nunca se borraba nada). La poda periódica viene DESACTIVADA a propósito: activarla en el primer arranque borraría meses de histórico sin que nadie haya visto el ajuste. Actívala desde Ajustes cuando los horizontes de abajo te cuadren. Edad máxima por tabla en días (0 = conservar siempre); request_stats se guarda mucho más que las muestras de alta frecuencia de gpu/server. La poda es por lotes, asíncrona y no bloqueante. |
| `STATS_RETENTION_SERVER_STATS_DAYS` | `90` | .env (avanzado; casi nunca hace falta) | Retención de estadísticas (stats/retention.py). Las tablas de stats solo crecían (nunca se borraba nada). La poda periódica viene DESACTIVADA a propósito: activarla en el primer arranque borraría meses de histórico sin que nadie haya visto el ajuste. Actívala desde Ajustes cuando los horizontes de abajo te cuadren. Edad máxima por tabla en días (0 = conservar siempre); request_stats se guarda mucho más que las muestras de alta frecuencia de gpu/server. La poda es por lotes, asíncrona y no bloqueante. |
| `STATS_RETENTION_INTERVAL_S` | `86400` | .env (avanzado; casi nunca hace falta) | Retención de estadísticas (stats/retention.py). Las tablas de stats solo crecían (nunca se borraba nada). La poda periódica viene DESACTIVADA a propósito: activarla en el primer arranque borraría meses de histórico sin que nadie haya visto el ajuste. Actívala desde Ajustes cuando los horizontes de abajo te cuadren. Edad máxima por tabla en días (0 = conservar siempre); request_stats se guarda mucho más que las muestras de alta frecuencia de gpu/server. La poda es por lotes, asíncrona y no bloqueante. |
| `STATS_RETENTION_BATCH_SIZE` | `10000` | .env (avanzado; casi nunca hace falta) | Retención de estadísticas (stats/retention.py). Las tablas de stats solo crecían (nunca se borraba nada). La poda periódica viene DESACTIVADA a propósito: activarla en el primer arranque borraría meses de histórico sin que nadie haya visto el ajuste. Actívala desde Ajustes cuando los horizontes de abajo te cuadren. Edad máxima por tabla en días (0 = conservar siempre); request_stats se guarda mucho más que las muestras de alta frecuencia de gpu/server. La poda es por lotes, asíncrona y no bloqueante. |

### Ciclo de vida de los modelos, admisión y workers

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `IDLE_TIMEOUT_SECONDS` | `300` | Ajustes → General | Inactividad antes de descargar un modelo on_demand, y cada cuánto se mira. |
| `IDLE_EVICTION_CHECK_INTERVAL_SECONDS` | `15` | Ajustes → GPUs | Inactividad antes de descargar un modelo on_demand, y cada cuánto se mira. |
| `MODEL_LOAD_WAIT_TIMEOUT_S` | `720` | Ajustes → GPUs | Espera máxima de una petición a que su modelo termine de cargar. |
| `PIN_AUTOLOAD_DELAY_S` | `60` | .env (avanzado; casi nunca hace falta) | Autocarga de los modelos PIN: retraso tras arrancar, espera adicional a las cargas en curso, y sondeo para recargarlos tras una expulsión. |
| `PIN_AUTOLOAD_MAX_WAIT_S` | `300` | .env (avanzado; casi nunca hace falta) | Autocarga de los modelos PIN: retraso tras arrancar, espera adicional a las cargas en curso, y sondeo para recargarlos tras una expulsión. |
| `PIN_RELOAD_POLL_INTERVAL_S` | `120` | Ajustes → GPUs | Autocarga de los modelos PIN: retraso tras arrancar, espera adicional a las cargas en curso, y sondeo para recargarlos tras una expulsión. |
| `INFERENCE_REQUEST_TIMEOUT_SECONDS` | `1500` | PATCH /ocabra/config (sin control en el panel) | Tiempo máximo de inferencia antes de cancelar y responder 504. |
| `BUSY_TIMEOUT_SECONDS` | `300` | .env (avanzado; casi nunca hace falta) | Vigilante de peticiones ocupadas (nunca por debajo del timeout de inferencia) y qué hacer: mark_error \| restart_worker. |
| `BUSY_TIMEOUT_ACTION` | `mark_error` | .env (avanzado; casi nunca hace falta) | Vigilante de peticiones ocupadas (nunca por debajo del timeout de inferencia) y qué hacer: mark_error \| restart_worker. |
| `MAX_INFLIGHT_PER_MODEL` | `32` | Ajustes → GPUs | Peticiones simultáneas por modelo (0 = sin límite) y en cola por hueco real del worker: el tope efectivo es min(MAX_INFLIGHT_PER_MODEL, huecos × esto). |
| `MAX_QUEUED_PER_SLOT` | `4` | .env (avanzado; casi nunca hace falta) | Peticiones simultáneas por modelo (0 = sin límite) y en cola por hueco real del worker: el tope efectivo es min(MAX_INFLIGHT_PER_MODEL, huecos × esto). |
| `PIPER_PARALLELISM` | `4` | .env (avanzado; casi nunca hace falta) | Huecos declarados de Piper (no tiene escalera de presets). |
| `WORKER_HEALTH_CHECK_INTERVAL_SECONDS` | `10` | .env (avanzado; casi nunca hace falta) | Salud y reinicio automático de workers. |
| `AUTO_RESTART_WORKERS` | `true` | .env (avanzado; casi nunca hace falta) | Salud y reinicio automático de workers. |
| `MAX_WORKER_RESTARTS` | `3` | .env (avanzado; casi nunca hace falta) | Salud y reinicio automático de workers. |
| `WORKER_RESTART_BACKOFF_SECONDS` | `5.0` | .env (avanzado; casi nunca hace falta) | Salud y reinicio automático de workers. |
| `WORKER_CIRCUIT_BREAKER_THRESHOLD` | `3` | .env (avanzado; casi nunca hace falta) | Cortocircuito ante un worker muerto que oCabra no puede detectar (Ollama): tras N fallos seguidos responde 503 sin reintentar durante el enfriamiento. |
| `WORKER_CIRCUIT_BREAKER_COOLDOWN_S` | `30` | .env (avanzado; casi nunca hace falta) | Cortocircuito ante un worker muerto que oCabra no puede detectar (Ollama): tras N fallos seguidos responde 503 sin reintentar durante el enfriamiento. |
| `TOKENIZE_TIMEOUT_S` | `5.0` | .env (avanzado; casi nunca hace falta) | Tope del POST /tokenize con el que se cuenta un prompt antes de rechazarlo. |
| `RUNTIME_PRESET_DEFAULT_OUTPUT_RESERVATION_TOKENS` | `4096` | .env (avanzado; casi nunca hace falta) | Tokens de salida que se suponen al elegir preset si el cliente no fija max_tokens (solo planificación, no limita la generación). |

### Razonamiento y salida

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `DEFAULT_REASONING_EFFORT` | `medium` | Ajustes → General | reasoning_effort que se aplica si el cliente no lo manda: low \| medium \| high \| off. extra_config.default_reasoning_effort del modelo lo pisa. |
| `REASONING_BUDGET_LOW_TOKENS` | `1000` | .env (avanzado; casi nunca hace falta) | Tope duro de tokens de pensamiento (llama.cpp) por nivel pedido; DEFAULT es el de una petición sin nivel. 0 = sin tope. |
| `REASONING_BUDGET_MEDIUM_TOKENS` | `4096` | .env (avanzado; casi nunca hace falta) | Tope duro de tokens de pensamiento (llama.cpp) por nivel pedido; DEFAULT es el de una petición sin nivel. 0 = sin tope. |
| `REASONING_BUDGET_HIGH_TOKENS` | `0` | .env (avanzado; casi nunca hace falta) | Tope duro de tokens de pensamiento (llama.cpp) por nivel pedido; DEFAULT es el de una petición sin nivel. 0 = sin tope. |
| `REASONING_BUDGET_DEFAULT_TOKENS` | `16384` | .env (avanzado; casi nunca hace falta) | Tope duro de tokens de pensamiento (llama.cpp) por nivel pedido; DEFAULT es el de una petición sin nivel. 0 = sin tope. |
| `REASONING_EFFORT_TEMPLATE_ALIASES` | `{"high":"xhigh"}` | .env (avanzado; casi nunca hace falta) | Traducción del nivel al vocabulario de las plantillas (JSON). Las de Qwen 3.5 solo aceptan xhigh/medium/low. |
| `DEFAULT_MAX_OUTPUT_TOKENS` | `32768` | .env (avanzado; casi nunca hace falta) | Tope de salida inyectado cuando el perfil no declara max_output_tokens. 0 = sin tope. |

### Routers, estimador de duración, Realtime

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `ROUTING_ENABLED` | `true` | Ajustes → Routing | false = los perfiles router se comportan como si no tuvieran destinos. |
| `ROUTER_CONFIDENCE_FLOOR` | `0.3` | Ajustes → Routing | Confianza mínima del estimador para que el router se fíe de él. |
| `ESTIMATOR_REFRESH_INTERVAL_S` | `1800` | .env (avanzado; casi nunca hace falta) | Estimador: recalibración desde request_stats, caché por estimación y tope. |
| `ESTIMATOR_CACHE_TTL_S` | `30` | .env (avanzado; casi nunca hace falta) | Estimador: recalibración desde request_stats, caché por estimación y tope. |
| `ESTIMATOR_MAX_ESTIMATE_S` | `7200` | .env (avanzado; casi nunca hace falta) | Estimador: recalibración desde request_stats, caché por estimación y tope. |
| `SESSION_PAUSE_THRESHOLD_S` | `120` | Ajustes → Prioridades | Sesiones Realtime: silencio para considerarla en pausa, para darla por abandonada, y TTL del latido en Redis. |
| `SESSION_MAX_IDLE_S` | `900` | Ajustes → Prioridades | Sesiones Realtime: silencio para considerarla en pausa, para darla por abandonada, y TTL del latido en Redis. |
| `SESSION_HEARTBEAT_TTL_S` | `300` | .env (avanzado; casi nunca hace falta) | Sesiones Realtime: silencio para considerarla en pausa, para darla por abandonada, y TTL del latido en Redis. |
| `REALTIME_DEFAULT_STT_MODEL` | — | Ajustes → General | Modelos STT/TTS por defecto de /v1/realtime y tope de razonamiento por sesión (0 = sin tope por defecto). |
| `REALTIME_DEFAULT_TTS_MODEL` | — | Ajustes → General | Modelos STT/TTS por defecto de /v1/realtime y tope de razonamiento por sesión (0 = sin tope por defecto). |
| `REALTIME_DEFAULT_REASONING_BUDGET` | `300` | .env (avanzado; casi nunca hace falta) | Modelos STT/TTS por defecto de /v1/realtime y tope de razonamiento por sesión (0 = sin tope por defecto). |
| `REALTIME_DEFAULT_REASONING_EFFORT` | `low` | Ajustes → General | Razonamiento de las sesiones que no piden uno (en voz, pensar es esperar). Vacío = el del modelo. |
| `REALTIME_DEFAULT_THINKING_AUDIO` | `off` | Ajustes → General | Sonidos de espera mientras el LLM piensa antes de sus primeras palabras: «on» los reproduce y «off» no. Cada sesión lo cambia con session.update (o una sola respuesta con response.create): thinking_audio, thinking_phrases, thinking_phrase_interval_s, thinking_sound y answer_cue. |
| `REALTIME_THINKING_PHRASES` | `["Déjame pensar…", "Sigo pensando…", "Ya casi lo tengo…"]` | Ajustes → General | Frases dichas en orden con la voz de la sesión (lista JSON; vacía = ninguna): la primera al empezar a pensar y cada siguiente a los N segundos de acabar la anterior. Agotadas, no se repiten. |
| `REALTIME_THINKING_PHRASE_INTERVAL_S` | `8` | Ajustes → General | Frases dichas en orden con la voz de la sesión (lista JSON; vacía = ninguna): la primera al empezar a pensar y cada siguiente a los N segundos de acabar la anterior. Agotadas, no se repiten. |
| `REALTIME_THINKING_SOUND` | `music` | Ajustes → General | Fondo entre frases: music (música de ascensor suave), tone (campanita cada 2,5 s), adaptive (la misma música por capas que cambian con el estado de la petición: transcribiendo, en cola, cargando, leyendo el prompt, pensando, usando una herramienta; empieza en cuanto la persona deja de hablar) o none (silencio). Y el tope de segundos de espera por respuesta. |
| `REALTIME_THINKING_MAX_S` | `120` | .env (avanzado; casi nunca hace falta) | Fondo entre frases: music (música de ascensor suave), tone (campanita cada 2,5 s), adaptive (la misma música por capas que cambian con el estado de la petición: transcribiendo, en cola, cargando, leyendo el prompt, pensando, usando una herramienta; empieza en cuanto la persona deja de hablar) o none (silencio). Y el tope de segundos de espera por respuesta. |
| `REALTIME_ANSWER_CUE` | `chime` | Ajustes → General | Señal justo antes de la respuesta si sonaron sonidos de espera, para distinguirlos de ella: chime (dos notas ascendentes) o none. |
| `REALTIME_THINKING_MIN_WAIT_S` | `5.0` | Ajustes → General | Sin sonidos de espera (música ni frases) si se espera que la respuesta empiece antes de estos segundos (estimador de duración). Si la espera sale más larga, o el modelo está cargando o en cola, empiezan igual. 0 = siempre. |
| `REALTIME_ERROR_CUE` | `descend` | Ajustes → General | Sonido si la respuesta falla, en vez de silencio: descend (dos notas descendentes) o none. |
| `REALTIME_MUSIC_DIR` | `/data/realtime/music` | .env (avanzado; casi nunca hace falta) | Biblioteca de música de espera (thinking_sound "file:<nombre>" o "shuffle"), gestionada desde el panel; montada desde ./data/realtime. |
| `REALTIME_THINKING_DUCK_DB` | `-14.0` | Ajustes → General | Cuánto baja la música de espera bajo una frase, en dB (<= 0; 0 = no baja), o "pause" para pararla mientras suena la frase (como antes de la 0.202). |
| `REALTIME_THINKING_PHRASE_GAIN_DB` | `-6.0` | Ajustes → General | Volumen de las frases de espera y de estado respecto a la voz de la respuesta, en dB (-6 = más bajas). |
| `REALTIME_STATUS_PHRASES_ENABLED` | `false` | Ajustes → General | Frase corta al cambiar de estado la espera (cargando, en cola, herramienta, error), con textos por estado (JSON; texto vacío = ese estado sin frase). |
| `REALTIME_STATUS_PHRASES` | `{"stt_loading": "Un momento, que me estoy despertando.", "queued": "Hay cola; enseguida estoy contigo.", "loading": "Dame un momento, estoy cargando.", "tool": "Voy a mirarlo.", "error": "Lo siento, algo ha fallado."}` | Ajustes → General | Frase corta al cambiar de estado la espera (cargando, en cola, herramienta, error), con textos por estado (JSON; texto vacío = ese estado sin frase). |
| `REALTIME_DEFAULT_TTS_CACHE` | `false` | Ajustes → General | Caché de audio de frases cortas (≤ N palabras) que la sesión ya dijo; cada sesión la cambia con session.update tts_cache. |
| `REALTIME_TTS_CACHE_MAX_WORDS` | `6` | .env (avanzado; casi nunca hace falta) | Caché de audio de frases cortas (≤ N palabras) que la sesión ya dijo; cada sesión la cambia con session.update tts_cache. |
| `REALTIME_DEFAULT_TTS_SPEED` | `1.0` | Ajustes → General | Velocidad de la voz en Realtime cuando ni la sesión (speed) ni el perfil de voz (request_defaults.speed) la fijan. 1.0 = normal; de 0.25 a 4.0. |
| `TTS_CACHE_DIR` | `/data/tts_cache` | .env (avanzado; casi nunca hace falta) | Caché de audio TTS (frases pedidas con cache:true en /v1/audio/speech, tts_cache en Realtime y las frases de espera). En modo normal va a memoria y a disco; cada entrada caduca N horas después de su último uso y se borra sola. En zero_data, solo memoria (el disco se vacía). |
| `TTS_CACHE_TTL_HOURS` | `168` | .env (avanzado; casi nunca hace falta) | Caché de audio TTS (frases pedidas con cache:true en /v1/audio/speech, tts_cache en Realtime y las frases de espera). En modo normal va a memoria y a disco; cada entrada caduca N horas después de su último uso y se borra sola. En zero_data, solo memoria (el disco se vacía). |
| `TTS_CACHE_MEMORY_MB` | `64` | .env (avanzado; casi nunca hace falta) | Caché de audio TTS (frases pedidas con cache:true en /v1/audio/speech, tts_cache en Realtime y las frases de espera). En modo normal va a memoria y a disco; cada entrada caduca N horas después de su último uso y se borra sola. En zero_data, solo memoria (el disco se vacía). |
| `TTS_CACHE_DISK_MB` | `1024` | .env (avanzado; casi nunca hace falta) | Caché de audio TTS (frases pedidas con cache:true en /v1/audio/speech, tts_cache en Realtime y las frases de espera). En modo normal va a memoria y a disco; cada entrada caduca N horas después de su último uso y se borra sola. En zero_data, solo memoria (el disco se vacía). |

### Ollama (un único daemon para todos sus modelos)

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `OLLAMA_ENABLED` | `false` | Backends (tarjeta del backend) | Ollama es opcional: oCabra descarga y actualiza su biblioteca sin él (al almacén con su formato) y llama.cpp sirve esos GGUF. true = hay daemon (perfil «ollama» de compose); lo activa también Backends → Ollama → Instalar. |
| `OLLAMA_BASE_URL` | `http://ollama:11434` | .env (avanzado; casi nunca hace falta) | Ollama es opcional: oCabra descarga y actualiza su biblioteca sin él (al almacén con su formato) y llama.cpp sirve esos GGUF. true = hay daemon (perfil «ollama» de compose); lo activa también Backends → Ollama → Instalar. |
| `OLLAMA_NODE_AUTOSTART` | `false` | .env (avanzado; casi nunca hace falta) | Imagen ocabra-node (pods): sin contenedor de Ollama, baja y arranca uno propio la primera vez que un modelo de Ollama lo necesita. El hub fija la versión (la de su Ollama) al lanzar el pod. |
| `OLLAMA_NODE_VERSION` | — | .env (avanzado; casi nunca hace falta) | Imagen ocabra-node (pods): sin contenedor de Ollama, baja y arranca uno propio la primera vez que un modelo de Ollama lo necesita. El hub fija la versión (la de su Ollama) al lanzar el pod. |
| `OLLAMA_NUM_PARALLEL` | `2` | Backends (tarjeta del backend) | Valores iniciales; se cambian en Ajustes → Ollama, que reescribe data/ollama/ollama.env y recrea el servicio. |
| `OLLAMA_MAX_CONTEXT` | `65536` | Backends (tarjeta del backend) | Valores iniciales; se cambian en Ajustes → Ollama, que reescribe data/ollama/ollama.env y recrea el servicio. |
| `OLLAMA_KEEP_ALIVE` | `30m` | .env (avanzado; casi nunca hace falta) | keep_alive al cargar (30m, 1h, 0 para descargar al terminar). |
| `OLLAMA_INVENTORY_SYNC_INTERVAL_SECONDS` | `15` | .env (avanzado; casi nunca hace falta) | keep_alive al cargar (30m, 1h, 0 para descargar al terminar). |
| `OLLAMA_INVENTORY_LOADED_GRACE_S` | `60` | .env (avanzado; casi nunca hace falta) | Gracia para que un modelo recién cargado aparezca en /api/ps. |
| `OLLAMA_RELOAD_SPILLED` | `true` | .env (avanzado; casi nunca hace falta) | Recargar un modelo WARM/PIN que se ha derramado a CPU cuando vuelve a caber entero en GPU (margen y enfriamiento por modelo). |
| `OLLAMA_RELOAD_SPILLED_MARGIN_MB` | `512` | .env (avanzado; casi nunca hace falta) | Recargar un modelo WARM/PIN que se ha derramado a CPU cuando vuelve a caber entero en GPU (margen y enfriamiento por modelo). |
| `OLLAMA_RELOAD_SPILLED_COOLDOWN_SECONDS` | `300` | .env (avanzado; casi nunca hace falta) | Recargar un modelo WARM/PIN que se ha derramado a CPU cuando vuelve a caber entero en GPU (margen y enfriamiento por modelo). |
| `OLLAMA_SHARED_MODELS_DIR` | — | .env (avanzado; casi nunca hace falta) | Almacén de modelos de Ollama dentro de la api (manifiestos + blobs): ahí descarga oCabra la biblioteca de Ollama. docker-compose.yml lo fija. |
| `COMPOSE_PROFILES` | — | .env (de la instalación) | Perfiles de compose activos: «ollama» arranca el daemon con el stack (setup.sh --with-ollama). Sin él, Ollama se instala desde Backends. |

### llama.cpp (llama_cpp / llamacpp_mks)

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `LLAMA_CPP_SERVER_BIN` | `/usr/local/bin/llama-server` | .env (avanzado; casi nunca hace falta) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_GPU_LAYERS` | `0` | Backends (tarjeta del backend) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_CTX_SIZE` | `4096` | Backends (tarjeta del backend) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_THREADS` | — | .env (avanzado; casi nunca hace falta) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_BATCH_SIZE` | `512` | .env (avanzado; casi nunca hace falta) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_UBATCH_SIZE` | `512` | .env (avanzado; casi nunca hace falta) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_FLASH_ATTN` | `false` | Backends (tarjeta del backend) | Valores por defecto de los workers; cada modelo los pisa en su extra_config y en sus presets. |
| `LLAMA_CPP_MLOCK` | `false` | .env (avanzado; casi nunca hace falta) | mlock fija en RAM una copia de pesos que ya están en la GPU; el contenedor no lo permite (RLIMIT_MEMLOCK=8 MB). Solo tiene sentido en CPU. |
| `LLAMA_CPP_EMBEDDINGS` | `false` | .env (avanzado; casi nunca hace falta) | mlock fija en RAM una copia de pesos que ya están en la GPU; el contenedor no lo permite (RLIMIT_MEMLOCK=8 MB). Solo tiene sentido en CPU. |
| `LLAMA_CPP_STARTUP_TIMEOUT_S` | `60` | .env (avanzado; casi nunca hace falta) | mlock fija en RAM una copia de pesos que ya están en la GPU; el contenedor no lo permite (RLIMIT_MEMLOCK=8 MB). Solo tiene sentido en CPU. |
| `LLAMA_CPP_CONT_BATCHING` | `true` | .env (avanzado; casi nunca hace falta) | mlock fija en RAM una copia de pesos que ya están en la GPU; el contenedor no lo permite (RLIMIT_MEMLOCK=8 MB). Solo tiene sentido en CPU. |
| `LLAMA_CPP_PARALLEL_SLOTS` | `1` | .env (avanzado; casi nunca hace falta) | Huecos por worker (1 = contexto entero para una petición). |
| `LLAMA_CPP_ADAPTIVE_ADMISSION_ENABLED` | `true` | .env (avanzado; casi nunca hace falta) | Reducir la concurrencia efectiva durante prefills grandes: con prompts de más de MEDIUM/LARGE tokens, como mucho N peticiones activas. |
| `LLAMA_CPP_MEDIUM_PREFILL_TOKENS` | `32768` | .env (avanzado; casi nunca hace falta) | Reducir la concurrencia efectiva durante prefills grandes: con prompts de más de MEDIUM/LARGE tokens, como mucho N peticiones activas. |
| `LLAMA_CPP_MEDIUM_PREFILL_MAX_CONCURRENCY` | `3` | .env (avanzado; casi nunca hace falta) | Reducir la concurrencia efectiva durante prefills grandes: con prompts de más de MEDIUM/LARGE tokens, como mucho N peticiones activas. |
| `LLAMA_CPP_LARGE_PREFILL_TOKENS` | `65536` | .env (avanzado; casi nunca hace falta) | Reducir la concurrencia efectiva durante prefills grandes: con prompts de más de MEDIUM/LARGE tokens, como mucho N peticiones activas. |
| `LLAMA_CPP_LARGE_PREFILL_MAX_CONCURRENCY` | `2` | .env (avanzado; casi nunca hace falta) | Reducir la concurrencia efectiva durante prefills grandes: con prompts de más de MEDIUM/LARGE tokens, como mucho N peticiones activas. |
| `LLAMA_CPP_OBSERVED_VRAM_APPLY` | `true` | .env (avanzado; casi nunca hace falta) | Usar la VRAM medida de un worker para ajustar la próxima admisión. |
| `LLAMA_CPP_LIVE_CONTEXT_ENABLED` | `false` | .env (avanzado; casi nunca hace falta) | Contexto en vivo (solo el fork): cambiar el contexto sin recargar, encoger antes de expulsar y volver a crecer en reposo. |
| `LLAMA_CPP_LIVE_CONTEXT_DRAIN_TIMEOUT_S` | `30.0` | .env (avanzado; casi nunca hace falta) | Contexto en vivo (solo el fork): cambiar el contexto sin recargar, encoger antes de expulsar y volver a crecer en reposo. |
| `VISION_ROOM_BUSY_WAIT_S` | `120.0` | .env (avanzado; casi nunca hace falta) | Una imagen a un modelo que tiene que recortar contexto para cargar su proyector de visión espera hasta estos segundos a que acaben sus otras peticiones (sin bloquear otras cargas) antes de dar vision_no_room. |
| `LLAMA_CPP_SHRINK_BEFORE_EVICT` | `true` | .env (avanzado; casi nunca hace falta) | Una imagen a un modelo que tiene que recortar contexto para cargar su proyector de visión espera hasta estos segundos a que acaben sus otras peticiones (sin bloquear otras cargas) antes de dar vision_no_room. |
| `LLAMA_CPP_AUTO_SPLIT_REBALANCE` | `true` | .env (avanzado; casi nunca hace falta) | Un reparto entre varias GPUs calculado por oCabra (preset con reparto automático) se adapta al cargar si una tarjeta no puede liberar su parte y las otras tienen sitio. Uno puesto a mano no se toca nunca. |
| `LLAMA_CPP_SHRINK_MIN_CONTEXT` | `32768` | .env (avanzado; casi nunca hace falta) | Un reparto entre varias GPUs calculado por oCabra (preset con reparto automático) se adapta al cargar si una tarjeta no puede liberar su parte y las otras tienen sitio. Uno puesto a mano no se toca nunca. |
| `LLAMA_CPP_REGROW_WHEN_IDLE` | `true` | .env (avanzado; casi nunca hace falta) | Un reparto entre varias GPUs calculado por oCabra (preset con reparto automático) se adapta al cargar si una tarjeta no puede liberar su parte y las otras tienen sitio. Uno puesto a mano no se toca nunca. |
| `LLAMA_CPP_MULTI_GPU_RESERVE_MB` | `{}` | Ajustes → GPUs | MB que los presets de dos GPU dejan libres por GPU al arrancar (JSON {"índice": MB}), y cuándo vuelven a ese contexto inicial tras crecer. Para otro modelo fijo en esa GPU (el hub: {"0":3300}, el whisper de su 3060). |
| `LLAMA_CPP_RETURN_TO_INITIAL_SECONDS` | `120` | Ajustes → GPUs | MB que los presets de dos GPU dejan libres por GPU al arrancar (JSON {"índice": MB}), y cuándo vuelven a ese contexto inicial tras crecer. Para otro modelo fijo en esa GPU (el hub: {"0":3300}, el whisper de su 3060). |

### vLLM

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `VLLM_GPU_MEMORY_UTILIZATION` | `0.9` | Backends (tarjeta del backend) | docker-compose.yml pasa 0.85 y true si no se fijan (en config.py: 0.9 y false). |
| `VLLM_ENFORCE_EAGER` | `true` | Backends (tarjeta del backend) | docker-compose.yml pasa 0.85 y true si no se fijan (en config.py: 0.9 y false). |
| `VLLM_USE_FLASHINFER_SAMPLER` | `false` | .env (avanzado; casi nunca hace falta) | docker-compose.yml pasa 0.85 y true si no se fijan (en config.py: 0.9 y false). |
| `VLLM_CACHE_ROOT` | `/data/backends/vllm/cache` | .env (avanzado; casi nunca hace falta) | docker-compose.yml pasa 0.85 y true si no se fijan (en config.py: 0.9 y false). |
| `VLLM_ATTENTION_BACKEND` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_ENABLE_PREFIX_CACHING` | `true` | Backends (tarjeta del backend) | Vacíos = lo que decida vLLM. |
| `VLLM_MAX_NUM_SEQS` | `16` | Backends (tarjeta del backend) | Vacíos = lo que decida vLLM. |
| `VLLM_MAX_NUM_BATCHED_TOKENS` | `8192` | Backends (tarjeta del backend) | Vacíos = lo que decida vLLM. |
| `VLLM_TENSOR_PARALLEL_SIZE` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_PIPELINE_PARALLEL_SIZE` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_MAX_MODEL_LEN` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_MODEL_IMPL` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_RUNNER` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_HF_OVERRIDES` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_CHAT_TEMPLATE` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_CHAT_TEMPLATE_CONTENT_FORMAT` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_GENERATION_CONFIG` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_OVERRIDE_GENERATION_CONFIG` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_TOOL_CALL_PARSER` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_TOOL_PARSER_PLUGIN` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_REASONING_PARSER` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_LANGUAGE_MODEL_ONLY` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_ENABLE_CHUNKED_PREFILL` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_KV_CACHE_DTYPE` | — | .env (avanzado; casi nunca hace falta) | Vacíos = lo que decida vLLM. |
| `VLLM_LIMIT_MM_PER_PROMPT_IMAGE` | `4` | PATCH /ocabra/config (sin control en el panel) | Imágenes por prompt en modelos multimodales (vLLM rechaza imágenes sin esto). |
| `VLLM_TRUST_REMOTE_CODE` | `false` | .env (avanzado; casi nunca hace falta) | Imágenes por prompt en modelos multimodales (vLLM rechaza imágenes sin esto). |
| `VLLM_DISABLE_LOG_REQUESTS` | `true` | .env (avanzado; casi nunca hace falta) | Imágenes por prompt en modelos multimodales (vLLM rechaza imágenes sin esto). |
| `RERANK_AUTO_TRUNCATE` | `true` | .env (avanzado; casi nunca hace falta) | /v1/rerank y /v1/score en vLLM: recortar cada par consulta+documento al contexto del modelo (truncate_prompt_tokens) en vez de responder 400 por un documento largo. Un truncate_prompt_tokens del cliente manda. |

### SGLang

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `SGLANG_PYTHON_BIN` | `/opt/sglang-venv/bin/python` | .env (avanzado; casi nunca hace falta) |  |
| `SGLANG_SERVER_MODULE` | `sglang.launch_server` | .env (avanzado; casi nunca hace falta) |  |
| `SGLANG_TENSOR_PARALLEL_SIZE` | — | .env (avanzado; casi nunca hace falta) |  |
| `SGLANG_CONTEXT_LENGTH` | — | Backends (tarjeta del backend) |  |
| `SGLANG_MEM_FRACTION_STATIC` | `0.9` | Backends (tarjeta del backend) |  |
| `SGLANG_TRUST_REMOTE_CODE` | `false` | .env (avanzado; casi nunca hace falta) |  |
| `SGLANG_DISABLE_RADIX_CACHE` | `false` | Backends (tarjeta del backend) |  |
| `SGLANG_STARTUP_TIMEOUT_S` | `120` | .env (avanzado; casi nunca hace falta) |  |

### TensorRT-LLM (opcional)

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `TENSORRT_LLM_ENABLED` | `false` | Backends (tarjeta del backend) |  |
| `TENSORRT_LLM_LAUNCH_MODE` | `binary` | .env (avanzado; casi nunca hace falta) | binary (trtllm-serve local) \| module (python -m) \| docker (contenedor NVIDIA). |
| `TENSORRT_LLM_PYTHON_BIN` | `/usr/bin/python3` | .env (avanzado; casi nunca hace falta) | binary (trtllm-serve local) \| module (python -m) \| docker (contenedor NVIDIA). |
| `TENSORRT_LLM_SERVE_BIN` | `/usr/local/bin/trtllm-serve` | .env (avanzado; casi nunca hace falta) | binary (trtllm-serve local) \| module (python -m) \| docker (contenedor NVIDIA). |
| `TENSORRT_LLM_SERVE_MODULE` | `tensorrt_llm.commands.serve` | .env (avanzado; casi nunca hace falta) | binary (trtllm-serve local) \| module (python -m) \| docker (contenedor NVIDIA). |
| `TENSORRT_LLM_DOCKER_BIN` | `/usr/bin/docker` | .env (avanzado; casi nunca hace falta) | binary (trtllm-serve local) \| module (python -m) \| docker (contenedor NVIDIA). |
| `TENSORRT_LLM_DOCKER_IMAGE` | `nvcr.io/nvidia/tensorrt-llm/release:latest` | .env (avanzado; casi nunca hace falta) | binary (trtllm-serve local) \| module (python -m) \| docker (contenedor NVIDIA). |
| `TENSORRT_LLM_HOST_HELPER_IMAGE` | `ocabra-api:slim` | .env (avanzado; casi nunca hace falta) | Imagen auxiliar para limpiar procesos TRT-LLM huérfanos en el host. |
| `TENSORRT_LLM_DOCKER_MODELS_MOUNT_HOST` | — | .env (avanzado; casi nunca hace falta) | Montajes host → contenedor de modelos y caché HF en modo docker. Las rutas del host las deriva docker-compose.yml de AI_MODELS_ROOT. |
| `TENSORRT_LLM_DOCKER_MODELS_MOUNT_CONTAINER` | `/data/models` | .env (avanzado; casi nunca hace falta) | Montajes host → contenedor de modelos y caché HF en modo docker. Las rutas del host las deriva docker-compose.yml de AI_MODELS_ROOT. |
| `TENSORRT_LLM_DOCKER_HF_CACHE_MOUNT_HOST` | — | .env (avanzado; casi nunca hace falta) | Montajes host → contenedor de modelos y caché HF en modo docker. Las rutas del host las deriva docker-compose.yml de AI_MODELS_ROOT. |
| `TENSORRT_LLM_DOCKER_HF_CACHE_MOUNT_CONTAINER` | `/data/hf_cache` | .env (avanzado; casi nunca hace falta) | Montajes host → contenedor de modelos y caché HF en modo docker. Las rutas del host las deriva docker-compose.yml de AI_MODELS_ROOT. |
| `TENSORRT_LLM_ENGINES_DIR` | — | .env (avanzado; casi nunca hace falta) | Montajes host → contenedor de modelos y caché HF en modo docker. Las rutas del host las deriva docker-compose.yml de AI_MODELS_ROOT. |
| `TENSORRT_LLM_BACKEND` | `trt` | .env (avanzado; casi nunca hace falta) | trt \| pytorch. |
| `TENSORRT_LLM_TOKENIZER_PATH` | — | .env (avanzado; casi nunca hace falta) | trt \| pytorch. |
| `TENSORRT_LLM_MAX_BATCH_SIZE` | — | Backends (tarjeta del backend) | trt \| pytorch. |
| `TENSORRT_LLM_CONTEXT_LENGTH` | — | Backends (tarjeta del backend) | trt \| pytorch. |
| `TENSORRT_LLM_TRUST_REMOTE_CODE` | `false` | .env (avanzado; casi nunca hace falta) | trt \| pytorch. |
| `TENSORRT_LLM_STARTUP_TIMEOUT_S` | `120` | .env (avanzado; casi nunca hace falta) | trt \| pytorch. |

### BitNet / Bonsai (bitnet.cpp y fork PrismML)

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `BITNET_SERVER_BIN` | `/usr/local/bin/bitnet-server` | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_PRISMML_SERVER_BIN` | `/usr/local/bin/bonsai-server` | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_GPU_LAYERS` | `0` | Backends (tarjeta del backend) |  |
| `BITNET_CTX_SIZE` | `4096` | Backends (tarjeta del backend) |  |
| `BITNET_THREADS` | — | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_BATCH_SIZE` | `512` | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_UBATCH_SIZE` | `128` | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_PARALLEL` | `1` | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_FLASH_ATTN` | `false` | Backends (tarjeta del backend) |  |
| `BITNET_MLOCK` | `true` | .env (avanzado; casi nunca hace falta) |  |
| `BITNET_CACHE_TYPE_K` | — | .env (avanzado; casi nunca hace falta) | KV cuantizada (q8_0, q4_0); vacío = f16. |
| `BITNET_CACHE_TYPE_V` | — | .env (avanzado; casi nunca hace falta) | KV cuantizada (q8_0, q4_0); vacío = f16. |
| `BITNET_STARTUP_TIMEOUT_S` | `30` | .env (avanzado; casi nunca hace falta) | KV cuantizada (q8_0, q4_0); vacío = f16. |
| `BITNET_COMMIT` | `main` | .env (avanzado; casi nunca hace falta) | Compilación desde fuente (backend/scripts/install_bitnet.sh y la imagen fat). |
| `BITNET_PRETUNED_MODEL` | `bitnet_b1_58-3B` | .env (avanzado; casi nunca hace falta) | Compilación desde fuente (backend/scripts/install_bitnet.sh y la imagen fat). |
| `BITNET_KERNEL_FLAVOR` | `tl2` | .env (avanzado; casi nunca hace falta) | Compilación desde fuente (backend/scripts/install_bitnet.sh y la imagen fat). |
| `BITNET_BUILD_JOBS` | `8` | .env (avanzado; casi nunca hace falta) | Compilación desde fuente (backend/scripts/install_bitnet.sh y la imagen fat). |
| `BITNET_ENABLE_CUDA` | `true` | .env (avanzado; casi nunca hace falta) | El fork PrismML (bonsai-server) necesita true para compilarse con CUDA; en false (lo que hacen los scripts si no se fija) sale un binario solo CPU. |
| `BITNET_CUDA_ARCHS` | `86` | .env (avanzado; casi nunca hace falta) | Arquitectura CUDA (86 = Ampere). Sin ella cmake usa "native" y falla dentro de un contenedor que no ve la GPU. |
| `BITNET_BUILD_PRISMML` | `false` | .env (avanzado; casi nunca hace falta) | Compilar también el fork PrismML (bonsai-server). Los scripts lo hacen por defecto (true); esta plantilla lo desactiva. |

### Voz: Whisper, whisper.cpp, VibeASR, Piper, Chatterbox, Voxtral

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `WHISPER_STARTUP_TIMEOUT_S` | `300` | Backends (tarjeta del backend) |  |
| `WHISPER_DIARIZER_IDLE_UNLOAD_S` | `300.0` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `WHISPER_DIARIZATION_EXTRA_MB` | `3400` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `WHISPER_EXTRA_PER_REQUEST_MB` | `350` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `WHISPERCPP_SERVER_BIN` | `/usr/local/bin/whisper-server` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `WHISPERCPP_THREADS` | `8` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `WHISPERCPP_STARTUP_TIMEOUT_S` | `120` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `WHISPERCPP_DIARIZATION_STARTUP_TIMEOUT_S` | `180` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `VIBEASR_PYTHON_BIN` | `/opt/vibeasr-venv/bin/python` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `VIBEASR_STREAM_SERVER_BIN` | `/usr/local/bin/asr_stream_server` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `VIBEASR_THREADS` | `8` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `VIBEASR_STARTUP_TIMEOUT_S` | `300` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `PIPER_PYTHON_BIN` | `/opt/piper-venv/bin/python` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `CHATTERBOX_PYTHON_BIN` | `/opt/chatterbox-venv/bin/python` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `VOXTRAL_PYTHON_BIN` | `/opt/voxtral-venv/bin/python` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |
| `VOXTRAL_STARTUP_TIMEOUT_S` | `300` | .env (avanzado; casi nunca hace falta) | Liberar el diarizador tras este tiempo sin peticiones diarizadas (0 = nunca) y lo que crece whisper sobre su estimación (diarizar, cada petición extra). |

### Diffusers (imagen)

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `DIFFUSERS_TORCH_DTYPE` | `bfloat16` | Backends (tarjeta del backend) | auto \| float16 \| bfloat16 \| float32. auto resuelve a fp16, que deja en NaN el codificador T5 de FLUX.2/SD3.5. |
| `DIFFUSERS_ENABLE_TORCH_COMPILE` | `false` | Backends (tarjeta del backend) | auto \| float16 \| bfloat16 \| float32. auto resuelve a fp16, que deja en NaN el codificador T5 de FLUX.2/SD3.5. |
| `DIFFUSERS_ENABLE_XFORMERS` | `false` | Backends (tarjeta del backend) | auto \| float16 \| bfloat16 \| float32. auto resuelve a fp16, que deja en NaN el codificador T5 de FLUX.2/SD3.5. |
| `DIFFUSERS_OFFLOAD_MODE` | `sequential` | Backends (tarjeta del backend) | none \| model \| sequential. sequential mantiene el pico en ~2-3 GB (más lento); none es el más rápido pero el modelo entero tiene que caber. |
| `DIFFUSERS_ALLOW_TF32` | `true` | Backends (tarjeta del backend) | none \| model \| sequential. sequential mantiene el pico en ~2-3 GB (más lento); none es el más rápido pero el modelo entero tiene que caber. |

### Energía, temperatura y coste

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `ENERGY_COST_EUR_KWH` | `0.15` | Ajustes → General | €/kWh para estimar el coste eléctrico. |
| `CPU_POWER_MAX_W` | — | .env (avanzado; casi nunca hace falta) | Potencia máxima de la CPU (W) para la barra de consumo. Vacío = límite RAPL o TDP conocido. |
| `THERMAL_CAP_ENABLED` | `true` | .env (de la instalación) | Tope térmico de hw-monitor (WSL2 no permite cambiar límites de potencia por NVML: setup.sh lo pone a false allí). |
| `GPU_THROTTLE_ENABLED` | `true` | Ajustes → GPUs | Recorte de potencia al llegar a MAX_TEMPERATURE_C, durante al menos el enfriamiento y hasta bajar el margen. En config.py está desactivado; esta plantilla lo activa (setup.sh lo desactiva en WSL2). |
| `MAX_TEMPERATURE_C` | `88` | Ajustes → GPUs | Recorte de potencia al llegar a MAX_TEMPERATURE_C, durante al menos el enfriamiento y hasta bajar el margen. En config.py está desactivado; esta plantilla lo activa (setup.sh lo desactiva en WSL2). |
| `GPU_THROTTLE_POWER_REDUCTION_PCT` | `20` | Ajustes → GPUs | Recorte de potencia al llegar a MAX_TEMPERATURE_C, durante al menos el enfriamiento y hasta bajar el margen. En config.py está desactivado; esta plantilla lo activa (setup.sh lo desactiva en WSL2). |
| `GPU_THROTTLE_COOLDOWN_S` | `300` | Ajustes → GPUs | Recorte de potencia al llegar a MAX_TEMPERATURE_C, durante al menos el enfriamiento y hasta bajar el margen. En config.py está desactivado; esta plantilla lo activa (setup.sh lo desactiva en WSL2). |
| `GPU_THROTTLE_RECOVERY_MARGIN_C` | `5` | Ajustes → GPUs | Recorte de potencia al llegar a MAX_TEMPERATURE_C, durante al menos el enfriamiento y hasta bajar el margen. En config.py está desactivado; esta plantilla lo activa (setup.sh lo desactiva en WSL2). |
| `OPENAI_REF_SMALL_INPUT` | `0.15` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_SMALL_OUTPUT` | `0.6` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_MEDIUM_INPUT` | `2.5` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_MEDIUM_OUTPUT` | `10.0` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_LARGE_INPUT` | `10.0` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_LARGE_OUTPUT` | `30.0` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_EMBEDDING_INPUT` | `0.1` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_AUDIO_STT_INPUT` | `6.0` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_TTS_INPUT` | `15.0` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |
| `OPENAI_REF_IMAGE_INPUT` | `40.0` | .env (avanzado; casi nunca hace falta) | Precios de referencia de OpenAI (USD por millón de tokens o equivalente) para la estimación de ahorro de las estadísticas. |

### Federación y nodos en la nube

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `FEDERATION_ENABLED` | `false` | Federación | Se configura desde la página Federación; esto son los valores de arranque. |
| `FEDERATION_NODE_NAME` | — | Federación | Se configura desde la página Federación; esto son los valores de arranque. |
| `FEDERATION_NODE_ID` | — | .env (avanzado; casi nunca hace falta) | Vacío = se genera y se guarda la primera vez. |
| `FEDERATION_ACCEPT_JOIN_REQUESTS` | `false` | Federación | Aceptar solicitudes de unión sin invitación (siguen necesitando aprobación). |
| `FEDERATION_HEARTBEAT_INTERVAL` | `30` | .env (avanzado; casi nunca hace falta) | Aceptar solicitudes de unión sin invitación (siguen necesitando aprobación). |
| `FEDERATION_PROXY_TIMEOUT_S` | `300` | .env (avanzado; casi nunca hace falta) | Aceptar solicitudes de unión sin invitación (siguen necesitando aprobación). |
| `FEDERATION_VERIFY_SSL` | `true` | .env (avanzado; casi nunca hace falta) | Aceptar solicitudes de unión sin invitación (siguen necesitando aprobación). |
| `FEDERATION_JOIN_POLL_INTERVAL_S` | `10` | .env (avanzado; casi nunca hace falta) | Aceptar solicitudes de unión sin invitación (siguen necesitando aprobación). |
| `FEDERATION_JOIN_URL` | — | .env (avanzado; casi nunca hace falta) | Nodo desatendido (p. ej. un pod): unirse a este hub al arrancar con esta invitación. Implica FEDERATION_ENABLED=true; abre un túnel saliente, así que el nodo no necesita URL pública. |
| `FEDERATION_JOIN_INVITE` | — | .env (avanzado; casi nunca hace falta) | Nodo desatendido (p. ej. un pod): unirse a este hub al arrancar con esta invitación. Implica FEDERATION_ENABLED=true; abre un túnel saliente, así que el nodo no necesita URL pública. |
| `FEDERATION_LOCAL_URL` | `http://127.0.0.1:8000` | .env (avanzado; casi nunca hace falta) | La api de este nodo vista desde sí mismo (atiende lo que llega por el túnel). |
| `OCABRA_CLOUD_SELF_DESTRUCT_MINUTES` | `0` | .env (avanzado; casi nunca hace falta) | Pod en la nube (lo fija el hub al lanzarlo): apagarse si lleva estos minutos sin túnel con el hub. 0 = nunca. |

### Agentes y MCP

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `MCP_TOOLS_CACHE_TTL_SECONDS` | `300` | .env (avanzado; casi nunca hace falta) |  |
| `MCP_DEFAULT_TOOL_TIMEOUT_SECONDS` | `60` | .env (avanzado; casi nunca hace falta) |  |
| `MCP_MAX_CONCURRENT_TOOL_CALLS` | `8` | .env (avanzado; casi nunca hace falta) |  |
| `MCP_RESULT_MAX_BYTES` | `262144` | .env (avanzado; casi nunca hace falta) |  |
| `AGENT_SUBAGENT_TIMEOUT_SECONDS` | `600` | .env (avanzado; casi nunca hace falta) |  |
| `AGENT_SUBAGENT_RESULT_MAX_BYTES` | `32768` | .env (avanzado; casi nunca hace falta) |  |
| `MCP_RESULT_STORE_MAX_BYTES` | `8388608` | .env (avanzado; casi nunca hace falta) | Por ejecución de agente, bytes de resultados de herramienta cortados que se guardan en memoria para que el modelo lea el resto con read_tool_result. Se liberan al acabar la ejecución y nunca van a disco. 0 = no se guarda nada. |
| `AGENT_ASYNC_MAX_TASKS` | `64` | .env (avanzado; casi nunca hace falta) | Máximo global de subagentes lanzados sin bloquear al padre. |
| `AGENT_ASYNC_MAX_TASKS_PER_USER` | `8` | .env (avanzado; casi nunca hace falta) | Máximo de subagentes no bloqueantes activos para un mismo usuario. |
| `AGENT_ASYNC_RESULT_TTL_SECONDS` | `900` | .env (avanzado; casi nunca hace falta) | Segundos que un resultado terminado sigue disponible en el buzón en memoria. |
| `AGENT_TREE_MAX_HOPS` | `32` | .env (avanzado; casi nunca hace falta) | Máximo total de hops LLM del agente raíz y todos sus descendientes. |
| `AGENT_TREE_MAX_TOOL_CALLS` | `64` | .env (avanzado; casi nunca hace falta) | Máximo total de llamadas a herramientas del árbol. |
| `AGENT_TREE_MAX_SUBAGENTS` | `16` | .env (avanzado; casi nunca hace falta) | Máximo total de invocaciones de subagentes del árbol. |
| `AGENT_TREE_MAX_TOKENS` | `131072` | .env (avanzado; casi nunca hace falta) | Máximo de tokens reportados del árbol; 0 desactiva este tope. |
| `AGENT_TREE_TIMEOUT_SECONDS` | `900` | .env (avanzado; casi nunca hace falta) | Tiempo máximo de pared del árbol en segundos; 0 lo desactiva. |
| `TRELLIS2_BASE_URL` | `http://trellis2:8080` | .env (avanzado; casi nunca hace falta) | Servicios interactivos opcionales (perfil "services" de compose: bash setup.sh --with-services) URL interna (health checks y descarga), URL pública que abre el navegador, GPU preferida, inactividad antes de liberar VRAM, espera a una generación en curso antes de expulsarlo (0 = inmediato, -1 = indefinido) y nombre del contenedor.  TRELLIS.2 (3D) |
| `TRELLIS2_UI_URL` | — | .env (avanzado; casi nunca hace falta) | Servicios interactivos opcionales (perfil "services" de compose: bash setup.sh --with-services) URL interna (health checks y descarga), URL pública que abre el navegador, GPU preferida, inactividad antes de liberar VRAM, espera a una generación en curso antes de expulsarlo (0 = inmediato, -1 = indefinido) y nombre del contenedor.  TRELLIS.2 (3D) |
| `TRELLIS2_PREFERRED_GPU` | `1` | Ajustes → Generación | Servicios interactivos opcionales (perfil "services" de compose: bash setup.sh --with-services) URL interna (health checks y descarga), URL pública que abre el navegador, GPU preferida, inactividad antes de liberar VRAM, espera a una generación en curso antes de expulsarlo (0 = inmediato, -1 = indefinido) y nombre del contenedor.  TRELLIS.2 (3D) |
| `TRELLIS2_IDLE_UNLOAD_SECONDS` | `300` | Ajustes → Generación | Servicios interactivos opcionales (perfil "services" de compose: bash setup.sh --with-services) URL interna (health checks y descarga), URL pública que abre el navegador, GPU preferida, inactividad antes de liberar VRAM, espera a una generación en curso antes de expulsarlo (0 = inmediato, -1 = indefinido) y nombre del contenedor.  TRELLIS.2 (3D) |
| `TRELLIS2_GENERATION_GRACE_PERIOD_S` | `120` | Ajustes → Generación | Servicios interactivos opcionales (perfil "services" de compose: bash setup.sh --with-services) URL interna (health checks y descarga), URL pública que abre el navegador, GPU preferida, inactividad antes de liberar VRAM, espera a una generación en curso antes de expulsarlo (0 = inmediato, -1 = indefinido) y nombre del contenedor.  TRELLIS.2 (3D) |
| `TRELLIS2_DOCKER_CONTAINER` | `ocabra-trellis2-1` | .env (avanzado; casi nunca hace falta) | Servicios interactivos opcionales (perfil "services" de compose: bash setup.sh --with-services) URL interna (health checks y descarga), URL pública que abre el navegador, GPU preferida, inactividad antes de liberar VRAM, espera a una generación en curso antes de expulsarlo (0 = inmediato, -1 = indefinido) y nombre del contenedor.  TRELLIS.2 (3D) |
| `TRELLIS2_PORT` | `8481` | .env (avanzado; casi nunca hace falta) | Puerto del host, prefijo ASGI si se sirve bajo un subpath (nunca una URL completa) y GPU física visible (no "all": el orden CUDA del contenedor no coincide con el NVML de oCabra). |
| `TRELLIS2_ROOT_PATH` | — | .env (avanzado; casi nunca hace falta) | Puerto del host, prefijo ASGI si se sirve bajo un subpath (nunca una URL completa) y GPU física visible (no "all": el orden CUDA del contenedor no coincide con el NVML de oCabra). |
| `TRELLIS2_NVIDIA_VISIBLE_DEVICES` | `1` | .env (avanzado; casi nunca hace falta) | Puerto del host, prefijo ASGI si se sirve bajo un subpath (nunca una URL completa) y GPU física visible (no "all": el orden CUDA del contenedor no coincide con el NVML de oCabra). |
| `COMFYUI_BASE_URL` | `http://comfyui:8188` | .env (avanzado; casi nunca hace falta) | ComfyUI |
| `COMFYUI_UI_URL` | — | .env (avanzado; casi nunca hace falta) | ComfyUI |
| `COMFYUI_PREFERRED_GPU` | `1` | Ajustes → Generación | ComfyUI |
| `COMFYUI_IDLE_UNLOAD_SECONDS` | `600` | Ajustes → Generación | ComfyUI |
| `COMFYUI_GENERATION_GRACE_PERIOD_S` | `120` | Ajustes → Generación | ComfyUI |
| `COMFYUI_DOCKER_CONTAINER` | `ocabra-comfyui-1` | .env (avanzado; casi nunca hace falta) | ComfyUI |
| `COMFYUI_PORT` | `8188` | .env (avanzado; casi nunca hace falta) | ComfyUI |
| `A1111_BASE_URL` | `http://a1111:7860` | .env (avanzado; casi nunca hace falta) | Automatic1111 |
| `A1111_UI_URL` | — | .env (avanzado; casi nunca hace falta) | Automatic1111 |
| `A1111_PREFERRED_GPU` | `1` | Ajustes → Generación | Automatic1111 |
| `A1111_IDLE_UNLOAD_SECONDS` | `600` | Ajustes → Generación | Automatic1111 |
| `A1111_GENERATION_GRACE_PERIOD_S` | `120` | Ajustes → Generación | Automatic1111 |
| `A1111_DOCKER_CONTAINER` | `ocabra-a1111-1` | .env (avanzado; casi nunca hace falta) | Automatic1111 |
| `A1111_PORT` | `7860` | .env (avanzado; casi nunca hace falta) | Automatic1111 |
| `ACESTEP_BASE_URL` | `http://acestep:7860` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_UI_URL` | — | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_PREFERRED_GPU` | `1` | Ajustes → Generación | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_IDLE_UNLOAD_SECONDS` | `1800` | Ajustes → Generación | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_GENERATION_GRACE_PERIOD_S` | `180` | Ajustes → Generación | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_DOCKER_CONTAINER` | `ocabra-acestep-1` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_MODE` | `gradio` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_GRADIO_PORT` | `7862` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_NVIDIA_VISIBLE_DEVICES` | `1` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_LLM_BACKEND` | `pt` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_INIT_SERVICE` | `true` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_CONFIG_PATH` | `acestep-v15-turbo` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_LM_MODEL_PATH` | `acestep-5Hz-lm-0.6B` | .env (avanzado; casi nunca hace falta) | ACE-Step (música). Modo gradio (UI en 7860) o api (REST en 8001; entonces la URL interna pasa a ser http://acestep:8001). |
| `ACESTEP_PROJECT_DIR` | `/opt/ace-step` | .env (avanzado; casi nunca hace falta) | Backend acestep (subproceso dentro de la api): checkout, tiempos, y una API REST externa a la que delegar en vez de lanzar el subproceso. compose fija ACESTEP_PROJECT_DIR a ACESTEP_ROOT (o /opt/ace-step si no está). |
| `ACESTEP_STARTUP_TIMEOUT_S` | `300` | .env (avanzado; casi nunca hace falta) | Backend acestep (subproceso dentro de la api): checkout, tiempos, y una API REST externa a la que delegar en vez de lanzar el subproceso. compose fija ACESTEP_PROJECT_DIR a ACESTEP_ROOT (o /opt/ace-step si no está). |
| `ACESTEP_GENERATION_TIMEOUT_S` | `600` | .env (avanzado; casi nunca hace falta) | Backend acestep (subproceso dentro de la api): checkout, tiempos, y una API REST externa a la que delegar en vez de lanzar el subproceso. compose fija ACESTEP_PROJECT_DIR a ACESTEP_ROOT (o /opt/ace-step si no está). |
| `ACESTEP_POLL_INTERVAL_S` | `1.0` | .env (avanzado; casi nunca hace falta) | Backend acestep (subproceso dentro de la api): checkout, tiempos, y una API REST externa a la que delegar en vez de lanzar el subproceso. compose fija ACESTEP_PROJECT_DIR a ACESTEP_ROOT (o /opt/ace-step si no está). |
| `ACESTEP_EXTERNAL_API_URL` | — | .env (avanzado; casi nunca hace falta) | Backend acestep (subproceso dentro de la api): checkout, tiempos, y una API REST externa a la que delegar en vez de lanzar el subproceso. compose fija ACESTEP_PROJECT_DIR a ACESTEP_ROOT (o /opt/ace-step si no está). |
| `GENERATION_GPU_UTIL_THRESHOLD_PCT` | `50` | Ajustes → Generación | % de uso de GPU que se toma como "generando" en servicios sin endpoint de estado (ACE-Step). |
| `UNSLOTH_BASE_URL` | `http://unsloth-studio:8000` | .env (avanzado; casi nunca hace falta) | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_UI_URL` | — | .env (avanzado; casi nunca hace falta) | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_PREFERRED_GPU` | `1` | Ajustes → Generación | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_IDLE_UNLOAD_SECONDS` | `0` | Ajustes → Generación | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_GENERATION_GRACE_PERIOD_S` | `-1` | Ajustes → Generación | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_DOCKER_CONTAINER` | `ocabra-unsloth-studio-1` | .env (avanzado; casi nunca hace falta) | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_IMAGE` | `unsloth/unsloth:latest` | .env (avanzado; casi nunca hace falta) | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_STUDIO_PORT` | `8889` | .env (avanzado; casi nunca hace falta) | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_NVIDIA_VISIBLE_DEVICES` | `1` | .env (avanzado; casi nunca hace falta) | Unsloth Studio (entrenamiento, chat y exportación a GGUF). Por defecto no se libera nunca por inactividad y se espera indefinidamente a que termine. |
| `UNSLOTH_JUPYTER_PASSWORD` | — | .env (avanzado; casi nunca hace falta) | Contraseña de Jupyter. Vacía = "ocabra": cámbiala si publicas el puerto. |
| `TRAINING_DATA_DIR` | `/data/training` | .env (avanzado; casi nunca hace falta) | Entrenamientos gestionados (página Entrenamiento): datasets y trabajos en TRAINING_DATA_DIR; imagen de Unsloth con la que se entrena en local y en pods; tope de horas y disco de un pod de entrenamiento. |
| `TRAINING_IMAGE` | `unsloth/unsloth:core-v0.1.926-beta` | .env (avanzado; casi nunca hace falta) | Entrenamientos gestionados (página Entrenamiento): datasets y trabajos en TRAINING_DATA_DIR; imagen de Unsloth con la que se entrena en local y en pods; tope de horas y disco de un pod de entrenamiento. |
| `TRAINING_POD_MAX_HOURS` | `12` | .env (avanzado; casi nunca hace falta) | Entrenamientos gestionados (página Entrenamiento): datasets y trabajos en TRAINING_DATA_DIR; imagen de Unsloth con la que se entrena en local y en pods; tope de horas y disco de un pod de entrenamiento. |
| `TRAINING_POD_DISK_GB` | `200` | .env (avanzado; casi nunca hace falta) | Entrenamientos gestionados (página Entrenamiento): datasets y trabajos en TRAINING_DATA_DIR; imagen de Unsloth con la que se entrena en local y en pods; tope de horas y disco de un pod de entrenamiento. |
| `WAKEWORD_TRAINING_IMAGE` | `ocabra-wakeword-trainer:latest` | .env (avanzado; casi nunca hace falta) | Palabras de activación (microWakeWord → ESPHome): imagen del entrenador; caché de recursos en el host (vacía = <TRAINING_DATA_DIR del host>/cache/wakeword); tope de memoria de TensorFlow en la GPU (lo único que se reserva); URL pública para la del manifiesto de ESPHome (vacía = PUBLIC_URL y, si tampoco hay, la de la petición); modelo de chat que sugiere casi palabras (vacío = el primer router de chat habilitado, recomendado-* primero). |
| `WAKEWORD_CACHE_HOST_DIR` | — | .env (avanzado; casi nunca hace falta) | Palabras de activación (microWakeWord → ESPHome): imagen del entrenador; caché de recursos en el host (vacía = <TRAINING_DATA_DIR del host>/cache/wakeword); tope de memoria de TensorFlow en la GPU (lo único que se reserva); URL pública para la del manifiesto de ESPHome (vacía = PUBLIC_URL y, si tampoco hay, la de la petición); modelo de chat que sugiere casi palabras (vacío = el primer router de chat habilitado, recomendado-* primero). |
| `WAKEWORD_TF_MEMORY_MB` | `7168` | .env (avanzado; casi nunca hace falta) | Palabras de activación (microWakeWord → ESPHome): imagen del entrenador; caché de recursos en el host (vacía = <TRAINING_DATA_DIR del host>/cache/wakeword); tope de memoria de TensorFlow en la GPU (lo único que se reserva); URL pública para la del manifiesto de ESPHome (vacía = PUBLIC_URL y, si tampoco hay, la de la petición); modelo de chat que sugiere casi palabras (vacío = el primer router de chat habilitado, recomendado-* primero). |
| `WAKEWORD_PUBLIC_BASE_URL` | — | .env (avanzado; casi nunca hace falta) | Palabras de activación (microWakeWord → ESPHome): imagen del entrenador; caché de recursos en el host (vacía = <TRAINING_DATA_DIR del host>/cache/wakeword); tope de memoria de TensorFlow en la GPU (lo único que se reserva); URL pública para la del manifiesto de ESPHome (vacía = PUBLIC_URL y, si tampoco hay, la de la petición); modelo de chat que sugiere casi palabras (vacío = el primer router de chat habilitado, recomendado-* primero). |
| `WAKEWORD_SUGGEST_MODEL` | — | .env (avanzado; casi nunca hace falta) | Palabras de activación (microWakeWord → ESPHome): imagen del entrenador; caché de recursos en el host (vacía = <TRAINING_DATA_DIR del host>/cache/wakeword); tope de memoria de TensorFlow en la GPU (lo único que se reserva); URL pública para la del manifiesto de ESPHome (vacía = PUBLIC_URL y, si tampoco hay, la de la petición); modelo de chat que sugiere casi palabras (vacío = el primer router de chat habilitado, recomendado-* primero). |
| `GATEWAY_PORT` | `9000` | .env (avanzado; casi nunca hace falta) | Gateway de servicios: puerto del host, URL pública del directorio de servicios y tiempos de arranque / aviso de actividad. |
| `DIRECTORY_UI_URL` | — | .env (avanzado; casi nunca hace falta) | Gateway de servicios: puerto del host, URL pública del directorio de servicios y tiempos de arranque / aviso de actividad. |
| `GATEWAY_STARTUP_TIMEOUT_S` | `180` | .env (avanzado; casi nunca hace falta) | Gateway de servicios: puerto del host, URL pública del directorio de servicios y tiempos de arranque / aviso de actividad. |
| `GATEWAY_TOUCH_INTERVAL_S` | `30` | .env (avanzado; casi nunca hace falta) | Gateway de servicios: puerto del host, URL pública del directorio de servicios y tiempos de arranque / aviso de actividad. |
| `GATEWAY_TRUSTED_PROXIES` | — | .env (avanzado; casi nunca hace falta) | Proxies delante del gateway (CIDR) cuyo X-Real-IP / X-Forwarded-For dan la IP real del cliente en el registro de accesos. Vacío = los de Caddy. |

### Interno — los fija docker-compose.yml o la imagen; no hace falta tocarlos

| Variable | Por defecto | Dónde | Descripción |
|---|---|---|---|
| `DOCKER_AGENT_URL` | `http://docker-agent:8790` | .env (avanzado; casi nunca hace falta) | Agente de Docker: el único contenedor con el socket. Compose ya pasa la URL a la api; vacía = sin agente (la api necesitaría el socket). |
| `DOCKER_AGENT_PORT` | `8790` | .env (avanzado; casi nunca hace falta) | Agente de Docker: el único contenedor con el socket. Compose ya pasa la URL a la api; vacía = sin agente (la api necesitaría el socket). |
| `DOCKER_AGENT_TOKEN_FILE` | `/run/ocabra-agent/token` | .env (avanzado; casi nunca hace falta) | Agente de Docker: el único contenedor con el socket. Compose ya pasa la URL a la api; vacía = sin agente (la api necesitaría el socket). |
| `COMPOSE_PROJECT_DIR` | `/opt/ocabra` | .env (avanzado; casi nunca hace falta) | Directorio del proyecto compose y fichero de entorno del daemon Ollama, tal como los ve el contenedor. |
| `OLLAMA_ENV_FILE` | `/opt/ocabra/data/ollama/ollama.env` | .env (avanzado; casi nunca hace falta) | Directorio del proyecto compose y fichero de entorno del daemon Ollama, tal como los ve el contenedor. |
| `DEBUG_LOG_LOAD_VRAM_SAMPLES` | `true` | .env (avanzado; casi nunca hace falta) | Traza por muestra de VRAM durante las cargas (diagnóstico). |
