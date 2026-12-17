# AGENTS.md — Guía para agentes de IA

Lo lee cualquier agente (Claude, GPT, Gemini…) que trabaje en este repositorio.
Las instrucciones operativas están en `CLAUDE.md`: léelo entero primero. Si hay
conflicto, manda la seguridad y el alcance que pida el usuario, luego
`CLAUDE.md`, luego este fichero.

## Proyecto

**oCabra** es un servidor de modelos de IA multi-GPU compatible con las APIs de
OpenAI (`/v1/*`) y Ollama (`/api/*`), con API de administración propia
(`/ocabra/*`), autenticación propia (JWT + API keys, grupos de acceso a
modelos), carga/descarga dinámica con políticas `pin`/`warm`/`on_demand`,
federación entre nodos y backends instalables en caliente. Hardware de
producción: RTX 3060 (12 GB) + RTX 3090 (24 GB).

## Documentación

- `docs/tareas/` — trabajo pendiente por líneas (**fuente de verdad**); se edita con `python3 .fulcrum/bin/tareas` y se valida con `tareas comprueba`. `docs/ROADMAP.md` es solo su índice; la historia, en `docs/archive/ROADMAP-hasta-2026-12.md`.
- `docs/PLAN.md` — arquitectura y estado.
- `docs/CONTRACTS.md` — interfaces entre módulos; si cambias uno, actualízalo.
- `docs/CONVENTIONS.md` — estilo y naming.
- `docs/tasks/` — documentos de los planes en curso (las tareas los citan con `ref:`); `docs/archive/` — planes ya entregados (solo consulta).
- `/docs`, `/docs/changelog`, `/docs/models` — documentación que sirve el propio servidor.

## Reglas de trabajo

- **Producción corre del checkout `/docker/ocabra`** y puede haber otras sesiones
  con cambios sin commitear: trabaja en un worktree propio, haz `git add` solo de
  tus ficheros y construye imágenes siempre desde un worktree limpio.
- No hay ownership por "streams" ni rama `dev`: el reparto lo decide el usuario
  en cada tarea. No toques ficheros que te haya dicho que están en obras.
- Commits: `<tipo>(<scope>): <descripción>` (`feat`, `fix`, `refactor`, `test`,
  `docs`, `chore`, `perf`), en español como el historial, uno por unidad lógica.
- Tests en `backend/tests/` o `frontend/src/__tests__/`; no des por terminado
  nada con tests en rojo.
- Variables de entorno nuevas: en `docs/config-reference.env` con comentario y
  regenerar `docs/CONFIG.md` (`cd backend && python scripts/gen_config_docs.py`);
  en `.env.example` solo si toda instalación debe verla. Si el panel la edita,
  añádela a `PANEL_LOCATIONS` en `backend/ocabra/config_catalog.py`. En el
  código, siempre `settings.<campo>` (pydantic-settings).
