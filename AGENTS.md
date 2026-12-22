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

## El proyecto

- Cómo se arranca: `docker compose up -d` (producción, en `/docker/ocabra`). En
  desarrollo: `cd backend && python -m uvicorn ocabra.main:app --reload --port 8000`
  y `cd frontend && npm run dev`. Migraciones: `cd backend && alembic upgrade head`.
- Cómo se prueba: backend con y sin Postgres (`cd backend && pytest`, y
  `env -u DATABASE_URL .venv/bin/python -m pytest -q -p no:cacheprovider`;
  trampas en `docs/knowledge/tests.md`), `ruff check .`; frontend con
  `npm test` y `npm run lint`. Si cambia la versión, los tests del changelog
  (`CLAUDE.md`, «Documentación que sirve el propio servidor»).
- Qué no se toca sin preguntar: `git push` y las etiquetas `vX.Y.Z` (publicar
  una actualiza solos los nodos con política `auto`); `docker-compose.yml`; las
  migraciones de Alembic existentes (no se borran); reiniciar o recrear
  servicios de producción y cargar modelos de prueba en las GPU del hub
  (`docs/knowledge/operacion.md`); `APP_VERSION` en `.env` (no se vuelve a
  añadir); lo que se guarda de las peticiones (privacidad, `CLAUDE.md`).

## Cómo trabajar

- No digas que algo está hecho o funciona sin la prueba delante: la salida
  del test, del build o del despliegue. Si no lo has podido comprobar, dilo.
- Ante un fallo, primero reprodúcelo y encuentra la causa; después arréglalo.
- Si el proyecto tiene tests, un fallo se arregla con un test que falla antes
  del arreglo y pasa después.
- Una revisión, de una persona o de otro agente, se comprueba punto por punto
  antes de aplicarla o rechazarla.

## Higiene del repositorio

- `.gitignore` al día desde el principio: al añadir un lenguaje, un gestor de
  paquetes o una herramienta, ignora lo que genera (dependencias, entornos
  virtuales, builds, cachés, logs) ANTES del primer commit que lo arrastraría.
- Si creas un `Dockerfile`, crea a la vez su `.dockerignore`: como mínimo
  `.git`, dependencias, builds y `.env*`.
- Nunca hagas commit de secretos ni de ficheros `.env`. Deja un `.env.example`
  con los nombres de las variables y sin valores.

## Dónde estás

Quien te habla probablemente te sigue desde la web o el móvil de Fulcrum, no
desde esta terminal: dale enlaces absolutos y clicables, nunca `localhost`.

**Contenedor de Fulcrum** (existe `FULCRUM_CONTAINER`) o **workspace de
Coder** (existe `CODER=true`), los dos con `VSCODE_PROXY_URI`:

- Cada puerto en el que escuches tiene su URL: `VSCODE_PROXY_URI` con
  `{{port}}` sustituido por el puerto:
  `echo "$VSCODE_PROXY_URI" | sed 's/{{port}}/5173/'`
- Ese enlace exige la sesión del usuario en Fulcrum (o en Coder): lo abre su
  navegador, no un `curl` desde fuera.
- Si el contenedor tiene escritorio, lo que abras con interfaz gráfica el
  usuario lo ve allí.
- La app se sirve en la raíz de un subdominio. Si el framework comprueba el
  `Host` (Vite `server.allowedHosts`, Django `ALLOWED_HOSTS`...), añade ese
  dominio.
- En Coder, lo que no esté bajo `$HOME` puede perderse al reiniciar el
  workspace (paquetes instalados con `apt`, `/tmp`).

**Otra máquina** (sin `VSCODE_PROXY_URI`): no hay proxy de puertos. Para
enseñar algo en un puerto, pregunta cómo exponerlo; no abras puertos al
exterior por tu cuenta.

**En las dos**: lanza los servidores de larga duración en segundo plano
(`tmux`, `nohup ... &`) y di cómo pararlos. Uno en primer plano bloquea tu
turno.

## Tareas

Las tareas del proyecto y su estado viven en `docs/tareas/`, un fichero por
línea de trabajo (lo cuenta `docs/tareas/README.md`). Dentro de Fulcrum se
llevan con sus herramientas de tareas; fuera, con `python3 .fulcrum/bin/tareas`.
Apunta ahí lo que te piden y lo que propones, y márcalo hecho cuando lo hayas
comprobado. Si trabajas para un agente que te supervisa, marcarlo hecho sólo
propone el cierre: él lo verifica y lo cierra. Lo que el usuario conteste en
una tarea está en su fichero de detalle, en «Del usuario».

## Conocimiento

Lo que se aprende trabajando en el proyecto vive en `docs/knowledge/`, una
entrada corta por cosa y un fichero por tema; `docs/knowledge/README.md` es su
índice. Léelo al empezar una tarea y busca ahí antes de rebuscar en el código.
Cuando aprendas algo que costó encontrar (por qué algo es así, cómo se hace,
qué falla), apúntalo en el momento; si una entrada ya no es cierta, corrígela
o márcala obsoleta. Dentro de Fulcrum, con sus herramientas de conocimiento;
fuera, con `python3 .fulcrum/bin/knowledge`. Las decisiones con alternativas
van a un ADR en `docs/DECISIONS/`; luego `python3 .fulcrum/bin/knowledge mapa`
pone al día su índice y `docs/README.md`, el mapa de qué va dónde.

## Trabajo concurrente

Puede haber otros agentes trabajando a la vez en este mismo repositorio.
Coordínate con ellos con las herramientas de Fulcrum (servidor MCP `fulcrum`).

- Haz commit sólo de tus ficheros (`git add <ruta>`), nunca `git add -A` ni
  `git commit -a`.
- Si ves cambios que no son tuyos, no los reviertas ni los incluyas.

## Reglas del coder

Las sigue cada sesión que un agente (el del proyecto) lanza para un encargo:
Fulcrum se las pasa con él, así que el encargo sólo trae lo propio de la
tarea. No van con quien trabaja directamente con el usuario. Ajústalas a este
proyecto.

- Trabaja en un worktree propio creado desde la rama principal, siempre en
  `.worktrees/<nombre>` dentro del proyecto
  (`git worktree add .worktrees/<nombre> -b <nombre> main`), no en la
  carpeta del proyecto ni fuera de ella: ahí Fulcrum lo ve y avisa de lo que
  queda sin integrar. Si el encargo lleva tarea, llámalo como ella
  (`agentes-180`). Si el encargo ya te deja en uno, sigue en él.
- Haz commit sólo de tus ficheros, por nombre (`git add <ruta>`).
- Sin push, merge, subida de versión ni despliegue: lo integra quien te lo
  encargó.
- La máquina es compartida: tests y builds de uno en uno y con límite de
  memoria. Es además la de producción: nada de cargar modelos en sus GPU,
  reiniciar servicios ni matar procesos por nombre (`docs/knowledge/operacion.md`).
- La versión y el changelog los sube quien integra: si tu cambio lo nota un
  cliente, di qué entrada de changelog haría falta.
- Un fallo se arregla con un test que falla antes y pasa después. Al final,
  los tests del proyecto enteros.
- Al terminar, devuelve tus commits, la salida de los tests, las decisiones
  que tomaste y lo que no pudiste comprobar.
