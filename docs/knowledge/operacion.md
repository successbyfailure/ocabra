---
nombre: Operar en producción (hub compartido)
siguiente: 9
---

- #1 [problema] No matar procesos por nombre en el hub: la api corre con el mismo uid que el usuario
  - comprobado: 2026-12-22
  La api y sus workers (llama-server, whisper…) corren con uid 1000, el mismo que el usuario makespace. pkill -x llama-server -U 1000 mató el 20/12 un worker de producción, y pkill -f <patrón> se mata a sí mismo si el patrón va en la orden. Guarda el PID al lanzar (con exec, o búscalo por puerto: cd X && cmd & da el PID del shell), comprueba con ps -p que es el tuyo y kill $PID; para GPU, confirma con nvidia-smi --query-compute-apps que murió.

- #2 [aprendizaje] Los ajustes del panel sólo existen dentro del proceso api
  - comprobado: 2026-12-22
  Lo guardado en Ajustes vive en server_config y main.py lo aplica a settings al arrancar (load_overrides → apply_overrides_to_settings). Un docker exec python que importe ocabra.config.settings ve los valores por defecto: el 17/11 así se recreó Ollama con 2 slots en vez de 1. Las acciones se prueban por su endpoint y la configuración real se lee con GET /ocabra/config. docker-agent sólo lee .env, nunca server_config.

- #3 [aprendizaje] Un modelo de prueba en el hub puede expulsar a los de producción
  - comprobado: 2026-12-22
  El hub no tiene GPU libre: preferred_gpus de un preset es preferencia, no restricción, y un PIN sin pin_permanent es expulsable. Un modelo de prueba que no cabe en su tarjeta se cuela en la otra a costa de producción (20/11 cortó una línea de un batch). Un llama-server lanzado a mano es peor: el planificador no lo ve y hace fallar cargas. Antes de cargar algo, mira la VRAM libre real (nvidia-smi) frente a lo que pedirá; si no cabe sin expulsar, ventana nocturna, un pod o un nodo propio.

- #4 [problema] docker-agent sigue viendo el docker-compose.yml y el .env viejos tras editarlos
  - comprobado: 2026-12-22
  docker-agent monta docker-compose.yml y .env como ficheros sueltos (:ro); git o sed -i cambian el inodo y el contenedor sigue viendo la versión anterior. Tras tocar cualquiera de los dos: docker compose up -d --no-build --force-recreate docker-agent.

- #5 [aprendizaje] La api no tiene socket de Docker ni root: lo de Docker va por docker-agent
  - comprobado: 2026-12-22
  Desde 0.106 la api corre como ${OCABRA_UID:-1000} sin /var/run/docker.sock, sin .env ni compose. Lo que necesite Docker es una operación con nombre en backend/ocabra/docker_agent/ops.py (el argv se construye en el agente), no un subprocess. Lo que escribe la api tiene que ser de uid 1000: si algo queda de root, backend/scripts/chown-api-data.sh (--dry-run primero). docker compose exec api corre como 1000; -u 0 para root.

- #6 [receta] Trabajos de horas desde una sesión: en un contenedor propio
  - comprobado: 2026-12-22
  Los procesos en segundo plano de la sesión (también setsid nohup) mueren al reiniciarse la sesión. Lo que dure horas y no gestione oCabra: docker run -d --name X --restart on-failure:5 --network host --user 1000:1000 -v <carpeta>:/w --label com.docker.compose.service=adhoc --label com.docker.compose.project=adhoc --entrypoint python ocabra-api:slim -I -u /w/script.py (sin las etiquetas hereda las del api y docker-agent lo confunde con él). Script reanudable, seguir con docker logs y borrar el contenedor al acabar.

- #7 [problema] La salida larga no va a /tmp: llena el tmpfs y deja la shell sin espacio
  - comprobado: 2026-12-22
  Volcar suites enteras de pytest o builds a /tmp llenó el 27/10 el tmpfs donde la herramienta de shell guarda su salida: todo comando, hasta echo, daba ENOSPC y sólo lo arregló el usuario. Deja que la salida se trunque (tail -N) o guárdala en el directorio de trabajo y bórrala al acabar.

- #8 [problema] API de modelos: POST sobre uno existente no cambia nada y DELETE borra los ficheros
  - comprobado: 2026-12-22
  POST /ocabra/models con un model_id que ya existe responde bien sin cambiar nada: para modificarlo, PATCH. DELETE /ocabra/models/{id} borra también los ficheros del disco por defecto (delete_files=True, api/internal/models.py): para quitar sólo la entrada, ?delete_files=false.
