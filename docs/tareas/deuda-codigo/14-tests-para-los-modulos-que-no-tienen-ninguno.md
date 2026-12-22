# Tarea deuda-codigo#14: Tests para los módulos que no tienen ninguno

## Qué cambia

Cada uno de estos módulos de producción gana su propio fichero de test en
`backend/tests/`, que ejerza su comportamiento principal (no sólo que importa):

- `backend/ocabra/api/internal/logical_models.py` — los endpoints, con el
  cliente de FastAPI de los demás tests de `api/internal`.
- `backend/ocabra/backends/piper_backend.py`
- `backend/ocabra/backends/mageflow_backend.py`
- `backend/ocabra/backends/flashvsr_backend.py`

Los backends se prueban sin GPU ni modelo descargado: arranque del proceso,
argumentos y respuesta simulados, como los tests de backends que ya existen.

## Qué queda fuera

- Los workers de `backend/workers/` (`mageflow_worker.py`,
  `flashvsr_worker.py`): necesitan GPU y pesos.
- Reordenar las carpetas de tests (eso es deuda-codigo#12).
- Cambiar el código de los módulos: si un test destapa un fallo, se apunta
  como tarea aparte.

## Lo decidido

- La lista sale del repaso del 22/12; los demás módulos de TST-03 ya tienen
  test (services, estimate, sessions, files, cost_calculator, chat_glue,
  upscaler).
- Deben pasar con y sin Postgres (`env -u DATABASE_URL`).
