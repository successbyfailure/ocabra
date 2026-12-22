---
nombre: Tests
siguiente: 3
---

- #1 [receta] Correr la suite de backend con y sin Postgres
  - comprobado: 2026-12-22
  Hay que pasarla de las dos formas: hubo tests que sólo fallaban con BD y otros sólo sin ella. Sin BD: cd backend && env -u DATABASE_URL .venv/bin/python -m pytest -q -p no:cacheprovider (los requires_db se saltan). Con BD: el contenedor postgres no publica puerto; usa su IP (docker inspect, cambia en cada redeploy) en DATABASE_URL; conftest.py la reescribe siempre a <db>_test y se niega a usar una base sin ese sufijo. El venv va alineado con backend/constraints.txt (pip install -r constraints.txt; nunca pip install -e ., egg-info es de root); es Python 3.13 y producción 3.11 (CI usa 3.11). Para ruff, RUFF_CACHE_DIR=/tmp/ruffcache-ocabra.

- #2 [problema] Trampas que hacen fallar un test sin que el código esté roto
  - comprobado: 2026-12-22
  GET /v1/models y GET /ocabra/models leen los agentes abriendo AsyncSessionLocal directamente: con un ModelManager simulado se cuelan los reales; parchea ocabra.api.openai.models._list_agent_model_entries y ocabra.api.internal.models._list_agent_entries. El pool del engine se liga al loop del primer test: la fixture autouse de conftest.py hace engine.dispose(); no la quites. Frontend: el entorno es es-ES ((1024).toLocaleString() da "1024") y Radix Tabs cambia con fireEvent.mouseDown, no con click.
