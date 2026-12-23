# Tarea deuda-codigo#2: Partir model_manager (casi 8.000 líneas) en piezas

REF-05 paso 4 (`docs/REVISION-2026-11-16.md`, Parte 3) junto con lo que queda
de REF-03 (vram-llamacpp#10, `docs/tasks/vram-arbiter-plan.md`, «Lo que queda
de REF-03 y por qué»). Plan del 23/12/2026 sobre `main` en 5cedde3c. Todas las
líneas `fichero:línea` son de ese commit.

**Es un traslado de código: el comportamiento no cambia.** Ningún paso cambia
un `await`, el orden de los locks, una espera, un umbral ni un mensaje de log.
Si al mover algo aparece un fallo, se apunta como tarea aparte y se arregla en
otro commit, nunca dentro del traslado.

Cómo se lee: **[C]** = comprobado en el código o con un script sobre el AST;
**[S]** = supuesto o estimado, sin comprobar.

## Qué cambia

`backend/ocabra/core/model_manager.py` (8.247 líneas [C]; la clase
`ModelManager` va de `:440` a `:8167`, con 197 métodos [C]) se parte en seis
piezas. `ModelManager` se queda como fachada: mantiene la API pública que usan
la API, el scheduler, los bucles y los tests, más el ciclo de carga y descarga
(la máquina de estados).

| Pieza | Fichero | Clase | Líneas que se llevan [C] |
|---|---|---|---|
| Tipos de estado | `core/model_state.py` (nuevo) | `ModelStatus`, `LoadPolicy`, `ModelState`, `ActiveRequest`, `ManagerWiring`, `ManagerHooks` | ~290 (de `:139-352`) |
| Catálogo | `core/model_catalog.py` (nuevo) | `ModelCatalog` | 684 (22 métodos) |
| Peticiones | `core/request_tracker.py` (nuevo) | `RequestTracker` | 592 (31 métodos) |
| Inventario Ollama | `core/ollama_inventory.py` (nuevo) | `OllamaInventory` | 451 (9 métodos) |
| Puertas y locks | `core/vram_arbiter.py` (ya existe, 395 líneas) | `VramArbiter` + `ModelLocks` + `LoadBook` | 222 (9 métodos) |
| Contexto en vivo | `core/live_context.py` (nuevo) | `LiveContext` | 386 (12 métodos) |
| Ejecutor de VRAM | `core/vram_arbiter.py` | `VramExecutor` | 1.465 + 1.085 (52 métodos) |
| Fachada | `core/model_manager.py` | `ModelManager` | quedan ~2.620 en métodos, ~2.900 en el fichero |

[C] Los tamaños salen de sumar `end_lineno - lineno + 1` de cada método.
La fachada no llega a las ~800 líneas que proponía la revisión del 16/11:
`_load_model` y sus etapas (~1.300 líneas) y la descarga, las variantes y los
bucles de inactividad (~800) se quedan. Sacarlos es otro paso (ver «Qué queda
fuera»).

## Mapa actual

Grupos de métodos de `ModelManager` con sus líneas, el estado que tocan y con
quién lo comparten. [C] Las listas de atributos y llamadas salen de recorrer el
AST de cada método (`self.<atributo>` y `self.<método>()`).

### G1. Puertas del árbitro y locks por modelo — `:601-746`, `:6637-6668`, `:6903-6956`

`_acquire_load_gate` `:601`, `_try_load_gate` `:627`, `_arbiter_for_request`
`:639`, `_holds_load_gate` `:671`, `_load_gate_busy` `:674`,
`_acquire_model_load_lock` `:679`, `_acquire_lock_unless` `:742`,
`_arbiter_for_resize` `:6637`, `_arbiter_for_unload` `:6903`.

- Estado: `_arbiter` / `_backend_load_gate` (`:465-466`, el mismo lock),
  `_load_locks` `:450`, `_load_lock_owners` `:589`. Las reglas de rendición
  leen `_load_in_progress` `:473` (lo escribe `_load_model` `:3526`, `:3651`).
- Lo comparten: la carga (`_load_model`), `unload` `:6818`, `resize_context`
  `:6568`, visión, whisper, el vigilante, `_regrow_if_room` `:6363`. Los
  `_load_locks` los crean también el catálogo (`add_model`,
  `_load_configs_from_db`, `delete_model`) y Ollama (`sync_ollama_models`).
- Fuera de `model_manager.py`: `api/internal/status.py:52-53` y
  `core/inference/loading.py:323-324` leen `_load_in_progress` y
  `_load_queue_waiters` con `getattr`.

### G2. Peticiones en vuelo y reclamos — `:748-1084`, `:1162-1197`, `:1253-1393`, `:1472-1584`, `:1648-1689`

`begin_request`, `annotate_request`, `rebind_request`, `cancel_request`,
`effective_inflight_cap` `:843`, `set_maintenance`/`is_in_maintenance`,
`try_begin_request` `:932`, `inflight_count`, `update_*_progress`,
`mark_request_first_token`, las instantáneas (`active_requests_snapshot`…),
`end_request` `:1253`, `is_busy`, `claim_for_eviction` `:1293`, `is_fresh`,
`release_eviction_claim`, `begin/end_claim_wait`, `_on_worker_count`,
`is_eviction_claimed`, `any_busy_worker_except`, `_busy_watchdog` `:1472`,
`_check_busy_timeouts` `:1484`, `mark_request_start/end` `:1671-1689`.

- Estado y lock: `_in_flight`, `_in_flight_lock` (**`threading.Lock`**,
  `:12`, `:499`; secciones sin `await`), `_active_requests`,
  `_eviction_claims` `:511`, `_claim_waiters`, `_went_idle_at`,
  `_fresh_until` `:523`, `_served_since_load` `:526`, `_background_only`
  `:506`, `_maintenance_models`, `_timeout_counts`, tarea
  `_busy_watchdog_task`.
- Lo comparten (escrituras de fuera del grupo) [C]:
  - `_fresh_until` y `_served_since_load`: `_commit_loaded_state` `:3288-3289`;
    `_served_since_load` también `_unload_locked` `:6964`.
  - `_background_only`: `_load_model` `:3672-3674` y
    `_make_room_for_background` `:4229-4245`.
  - `_went_idle_at` lo lee `_followup_grace` `:1989` (ejecutor).
  - `_check_busy_timeouts` llama a `unload` y `_publish_event`.
- Fuera: `api/internal/stats.py:419-420` (`_in_flight_lock`,
  `_active_requests`), `api/internal/status.py:62` (`_in_flight`).

### G3. Inventario de Ollama — `:1199-1251`, `:1395-1470`, `:2184-2275`, `:7083-7123`, `:7630-7822`

`resolve_ollama_num_ctx_cap`, `_resolve_ollama_num_ctx_cap`,
`get_ollama_state_by_name`, `_infer_ollama_gpu_map`, `_reconcile_ollama_state`
`:2184`, `_prepare_ollama_runtime_switch` `:7083`, `sync_ollama_models`,
`discover_ollama_resident_models`, `sync_ollama_inventory` `:7675`.

- Estado propio: solo `_ollama_ctx_cap_cache`. Escribe en `_states`,
  `_load_locks` y `_live_context_unsupported` (`:7800`).
- Llama fuera: `unload`, `is_busy`, `_publish_event`,
  `_notify_event_listeners`, `_forget_worker_pid`. Lo llama el ejecutor:
  `_admit_gpu_load` → `_reconcile_ollama_state`.

### G4. Contexto en vivo de llama.cpp — `:5300-5354`, `:6278-6387`, `:5696-5740`, `:6568-6786`

`_initial_live_context`, `_worker_vram_by_gpu` `:5327`,
`_can_change_context_live` `:5338`, `_registered_backend`,
`_missing_vram_to_grow`, `_room_to_grow_to`, `_partial_grow_target`,
`_return_to_initial` `:6339`, `_regrow_if_room` `:6356`,
`_record_vram_curve_point` `:5696`, `resize_context` `:6568`,
`_resize_context_held` `:6670`.

- Estado: `_live_context_unsupported` `:571` (lo tocan también la carga
  `:3279`, `:3697`, la descarga `:7005` y Ollama `:7800`), `_regrow_pending`
  `:568` (lo lee `check_idle_evictions` `:7388-7412`).
- Toma el árbitro (`_arbiter_for_resize`) y el lock del modelo; publica
  eventos.
- Fuera: `core/context_probe_service.py:606`, `:728` (`_worker_vram_by_gpu`).

### G5. Ejecutor de VRAM — `:1590-1646`, `:1691-2140`, `:4046-4276`, `:4278-5184`, `:5356-5666`, `:5668-6276`, `:6477-6566`

Lo que REF-03 dejó en `ModelManager` [C]:

- Candidatos y paso único: `_is_reserved_by_realtime_session` `:1590`,
  `_session_held_on_gpu`, `_raise_if_session_blocks` `:1614`,
  `_get_eviction_candidates` `:1691`, `_get_pressure_eviction_candidates`
  `:4975`, `_drain_wait_budget_s`, `_drain_timeout_for`, `_wait_drained`
  `:1748`, `_background_refuses`, `_evict_for_space` `:1790`,
  `_evict_last_resort_for_space` `:1815`, `_evict_one` `:1855`,
  `_followup_grace` `:1959`, `_wait_fresh` `:1320`, `_drain_or_preempt`
  `:2006`.
- Vigilante: `_vram_watchdog` `:2059`, `_watchdog_overage_mb`.
- Servicios y fondo: `ensure_vram_free` `:4046`, `_reserve_for_service`,
  `_make_room_for_background` `:4180`, `_background_load_gpu`.
- Admisión: `_admit_gpu_load` `:4278` (299 líneas), `_admit_rebalancing_shards`
  `:4578`, `_assign_gpus_for_load` `:4669` (305 líneas).
- Lecturas y esperas: `_refresh_live`, `_get_vram_free_snapshot`,
  `_wait_for_free_vram`, `_evict_services_on_gpu`, `_wait_for_vram_released`
  `:5143`, `_physical_mb_on_gpu`, `_fresh_free_vram`.
- Encoger: `_try_shrink_for_space` `:5356`, `_wait_for_shrink_published`,
  `_reload_cost_seconds`, `_evict_cheap_then_shrink` `:5546`,
  `_relieve_gpu_cheaply`, `_shrink_exactly`, `_shrink_candidate_for_load`.
- Whisper: `make_room_for_whisper` `:5742` y su reserva (`:5810-5980`),
  `evict_for_whisper`, `_evict_for_whisper_gated`.
- Visión: `_vision_cost_estimate`, `make_room_for_vision` `:6129`,
  `_vision_needs_room`, `_make_room_for_vision_held`, `release_vision_by_reload`.
- Crecer: `grow_context_back` `:6512`.

Estado: `_drain_deadlines` `:594` (lo escribe `_load_model` `:3532`, `:3653`),
`_eviction_wait_for` `:543` (lo lee `get_load_phase` `:1105` para el panel),
`_evicted_for` `:527` (lo consume `_unload_locked` `:6965` para las
estadísticas de expulsión), `_shrink_capacity` `:574`, `_whisper_reservations`,
`_whisper_diarized_at`, `_rebalanced_splits`, tarea `_vram_watchdog_task`.

Llama fuera del grupo [C]: `unload`, `resize_context` y los auxiliares de G4,
los de G2 (`is_busy`, `claim_for_eviction`, `release_eviction_claim`,
`is_fresh`, `_in_flight_count`, `_on_worker_count`, `inflight_count`), las
puertas de G1, `_reconcile_ollama_state` (G3), `_estimate_load_footprint` y
`get_expected_load_seconds` (carga), `_create_background_task`.

Fuera: `core/context_probe_service.py:730`, `:736` y
`core/backend_process_manager.py:268` (`_get_vram_free_snapshot`,
`_wait_for_vram_released`); `core/runtime_coordinator.py:757`
(`_is_reserved_by_realtime_session`); `core/background_requests.py`
(`_make_room_for_background`, por docstring).

### G6. Catálogo — `:2438-2742`, `:7485-7628`, `:7824-8167`

`_load_configs_from_db`, `_derived_extra_config`, `_share_capabilities_with_base`,
`_parse_datetime`, `touch_last_request_at`, `mark_runtime_request`,
`warm_template_capabilities`, huellas de tokenizador, `default_backend_of`,
`note_default_backend`, `is_default_deployment`, `get_state`, `list_states`,
`_canonical_runtime_model_id` `:5204`, `add_model` `:7824`,
`set_registry_metadata`, `update_config` `:8039`, `delete_model` `:8139`,
oyentes de eventos.

- Estado: **`_states`** `:449` (lo lee todo el mundo: 212 usos en 46 ficheros
  de test [C] y 8 módulos de producción [C]: `api/internal/status.py`, `trtllm.py`, `api/openai/batches.py`, `bootstrap.py`, `core/auto_setup.py`, `context_probe_service.py`, `backend_process_manager.py`, `runtime_coordinator.py`), `_persisted_model_ids`,
  `_default_backends`, `_event_listeners`.
- E/S con Redis en este grupo: `_publish_event` `:2568` (`publish`),
  `_persist_state` `:2596` (`set_key`), `_hydrate_last_request_at_from_redis`
  `:2605` (`get_key`), `_purge_orphan_redis_states`.

### G7. Lo que se queda en la fachada

`__init__`, `start`/`stop`, autocarga de PIN y su vigilante, la carga
(`_estimate_load_footprint` `:2744` … `_load_model` `:3401` …
`_record_model_load_stat`, `get_expected_load_seconds`, opciones de vLLM y
bitnet, `_llama_cpp_base_placement`, `_project_llama_cpp_vram` `:6405`,
`_calibrate_after_load` `:6444`, `_projected_shares`), `unload` `:6818` y
`_unload_locked` `:6958`, variantes (`downsize_runtime`,
`_downgrade_runtime_variant`, `can_downsize_runtime`), `check_idle_evictions`
`:7377`, `check_preferred_gpu_replacements` `:7289`, `load`, `cancel_load`,
`runtime_transition`, `get_load_phase`, setters de colaboradores tardíos, la
E/S de Redis de G6 y `_create_background_task`.

### Colaboradores que llegan tarde [C]

`_service_manager`, `_session_registry`, `_duration_estimator` y
`_batch_priority` se ponen después de construir (`set_*`, `:1648-1669`,
`:2155`). Los tests además reasignan en caliente `mm._gpu_scheduler` (8
sitios), `mm._gpu_manager` (4), `mm._duration_estimator` (3),
`mm._service_manager` (2), `mm._worker_pool` (1) y reasignan `mm._states` (6).
Ninguna pieza puede guardarse una copia de estos al construirse.

## Piezas finales

```mermaid
graph TD
  MM[ModelManager · fachada<br/>carga, descarga, variantes, E/S Redis]
  CAT[ModelCatalog<br/>model_catalog.py]
  REQ[RequestTracker<br/>request_tracker.py]
  OLL[OllamaInventory<br/>ollama_inventory.py]
  ARB[VramArbiter + ModelLocks + LoadBook<br/>vram_arbiter.py]
  LIVE[LiveContext<br/>live_context.py]
  EXE[VramExecutor<br/>vram_arbiter.py]
  ST[model_state.py<br/>tipos, ManagerWiring, ManagerHooks]
  MM --> CAT & REQ & OLL & ARB & LIVE & EXE
  REQ --> CAT
  OLL --> CAT & REQ & ARB
  LIVE --> CAT & REQ & ARB
  EXE --> CAT & REQ & LIVE & ARB
  CAT & REQ & OLL & LIVE & EXE --> ST
  EXE -. hooks: unload, reconcile_ollama, estimate_footprint, expected_load_s, spawn .-> MM
  REQ -. hooks: unload, publish_event, alert .-> MM
```

Las flechas continuas son referencias que se pasan al construir; ninguna
pieza importa `model_manager` (sería circular). Las punteadas son **hooks**:
callables que la fachada construye en `model_manager.py` y que resuelven su
destino **al llamarse** (`lambda *a, **k: self.unload(*a, **k)`,
`lambda *a, **k: publish_system_alert(*a, **k)`). Así un test que sustituye
`mm.unload` o parchea `ocabra.core.model_manager.publish` sigue interceptando
la llamada aunque la haga otra pieza, y no hay `await` nuevo: el hook
devuelve la misma corrutina.

### Dueño de cada estado

| Estado / lock / tarea | Dueño | Quién más lo toca y cómo |
|---|---|---|
| `_states`, `_persisted_model_ids`, `_default_backends`, `_event_listeners` | `ModelCatalog` | todos leen `catalog.states` cada vez (nunca una copia guardada entre `await`) |
| `_in_flight`, `_in_flight_lock` (threading), `_active_requests`, `_eviction_claims`, `_claim_waiters`, `_went_idle_at`, `_fresh_until`, `_served_since_load`, `_background_only`, `_maintenance_models`, `_timeout_counts`, `_busy_watchdog_task` | `RequestTracker` | la carga llama a `requests.on_loaded(id)` (las dos escrituras de `:3288-3289`), la descarga a `requests.take_served(id)` (`:6964`), `_load_model`/fondo a `requests.mark_background_only` / `clear_background_only`; el ejecutor solo usa métodos |
| `_ollama_ctx_cap_cache` | `OllamaInventory` | — |
| árbitro (`_arbiter`, `_backend_load_gate`), `_load_locks`, `_load_lock_owners` | `VramArbiter` (+ `ModelLocks` en el mismo fichero) | catálogo y Ollama llaman a `locks.ensure(id)` / `locks.forget(id)` |
| `_load_in_progress`, `_load_queue_waiters` | `LoadBook` en `vram_arbiter.py` | los escribe `_load_model` dentro de la puerta, como hoy; lo leen las reglas de rendición |
| `_live_context_unsupported`, `_regrow_pending` | `LiveContext` | carga, descarga y Ollama llaman a `live.forget(id)` / `live.mark_unsupported(id)` |
| `_drain_deadlines`, `_eviction_wait_for`, `_evicted_for`, `_shrink_capacity`, `_whisper_reservations`, `_whisper_diarized_at`, `_rebalanced_splits`, `_vram_watchdog_task` | `VramExecutor` | `_load_model` abre y cierra el presupuesto de drenado (`vram.open_drain_budget` / `close_drain_budget`); `_unload_locked` hace `vram.evicted_for.pop`; `get_load_phase` lee `vram.eviction_wait_for` |
| `_gpu_manager`, `_gpu_scheduler`, `_worker_pool`, `_service_manager`, `_session_registry`, `_duration_estimator`, `_batch_priority` | `ManagerWiring` (un objeto compartido) | todas las piezas leen `wiring.x` en cada uso; los `set_*` y las reasignaciones de los tests escriben ahí |
| `_load_started_at`, `_load_tasks`, `_runtime_transitions`, `_pin_*`, `_preferred_gpu_move_at`, `_background_gave_up_at`, `_expected_load_cache`, `_last_projection`, `_service_gpu_waiters`, `_stopped`, `_pin_autoload_task` | fachada | — |

Orden de locks: **no cambia**. Carga: lock de M → árbitro; todo lo demás:
árbitro → lock de V; el lock de peticiones (`threading.Lock`) nunca se toma
con un `await` dentro. Al quedar árbitro y locks por modelo en el mismo
fichero, el argumento de no-interbloqueo de `vram-arbiter-plan.md` se puede
leer entero en un sitio.

### Qué recibe cada pieza

- `ModelCatalog(wiring, locks, hooks)` — hooks: `publish_event`,
  `persist_state`, `unload` (`delete_model`), `spawn`.
- `RequestTracker(catalog, wiring, hooks)` — hooks: `unload`,
  `publish_event`, `alert` (`_check_busy_timeouts`).
- `OllamaInventory(catalog, requests, locks, live, wiring, hooks)` — hooks:
  `unload`, `publish_event`, `notify_listeners`, `forget_worker_pid`.
- `VramArbiter` gana `locks: ModelLocks` y `loads: LoadBook`; sus reglas
  (`for_request`, `for_unload`, `for_resize`) dejan de ser métodos de la
  fachada.
- `LiveContext(catalog, requests, arbiter, wiring, hooks)` — hooks:
  `publish_event`, `spawn`.
- `VramExecutor(catalog, requests, live, arbiter, wiring, hooks)` — hooks:
  `unload`, `reconcile_ollama`, `estimate_load_footprint`,
  `expected_load_seconds`, `spawn`.

La fachada construye todo en `__init__` en ese orden y expone
`mm.catalog`, `mm.requests`, `mm.ollama`, `mm.live`, `mm.vram` y
`mm._arbiter`.

### Qué queda en la fachada

- **API pública igual**: cada método público que se va (`try_begin_request`,
  `ensure_vram_free`, `make_room_for_whisper`, `resize_context`,
  `sync_ollama_inventory`, `list_states`…) se queda como delegador de una
  línea. Lo usan la API, el scheduler (`core/scheduler.py:249-309`), los
  bucles y los `MagicMock(spec=ModelManager)` de los tests.
- **Alias de estado** como propiedades (con setter cuando un test reasigna):
  `_states`, `_in_flight`, `_in_flight_lock`, `_active_requests`,
  `_load_in_progress`, `_load_queue_waiters`, `_load_locks`, `_arbiter`,
  `_eviction_wait_for`, `_whisper_reservations`, `_gpu_manager` y los demás
  de `ManagerWiring`. Devuelven el mismo objeto del dueño, así que leer y
  mutar sigue funcionando en los ~300 sitios de test y en los 8 módulos de
  producción que los leen.
- **Ningún delegador privado** de un método que se ha ido (ver la sección
  siguiente).

### Cómo se resuelven los tests que parchean privados

[C] Cuenta sobre `backend/tests` (cota superior: incluye sustituciones sobre
`MagicMock`, que no se ven afectadas):

| Paso | Sustituciones de métodos privados que se van | Usos de privados que se van | Usos del estado que se va |
|---|---|---|---|
| Catálogo | 8 en 3 ficheros | 10 | 212 en 46 (`_states`: se quedan por el alias) |
| Peticiones | 0 | 5 | 91 en 15 (alias) |
| Ollama | 3 en 2 | 5 | 0 |
| Puertas | 0 | 14 | 61 en 17 (alias) |
| Contexto en vivo | 9 en 5 | 20 | 1 |
| Ejecutor A | 50 en 8 | 109 | 17 en 6 |
| Ejecutor B | 12 en 5 | 27 | 0 |

El problema: un test que hace `mm._try_shrink_for_space = AsyncMock(...)`
espera que `_evict_one` llame a su doble. Si `_evict_one` vive en
`VramExecutor` y llama a `self._try_shrink_for_space`, el doble ya no se usa y
el test puede **pasar sin probar nada**. Reglas:

1. **Se redirige el test a la pieza** (`mm.vram._try_shrink_for_space = …`,
   `monkeypatch.setattr(mm.vram, "_admit_gpu_load", …)`), en el mismo commit
   que el traslado. Es un cambio mecánico de la diana, no del test.
2. **La fachada no deja delegadores privados** de lo que se ha ido. Así
   `monkeypatch.setattr` y `patch.object` fallan con `AttributeError` (piden
   que el atributo exista) y una llamada directa `mm._evict_one(...)` también.
3. **Guarda contra la asignación directa** (la única que no falla sola):
   `ModelManager.__setattr__` mira un `_MOVED = {"_evict_one": "vram", …}` y
   lanza `AttributeError("_evict_one vive ahora en mm.vram")`. Cuesta una
   búsqueda en un dict por asignación en la fachada; en producción nadie
   asigna esos nombres.
4. **Parches de módulo** (`patch("ocabra.core.model_manager.X")`) [C]:
   `settings.*`, `asyncio.sleep` y `observed_vram.*` parchean el objeto
   compartido y siguen valiendo desde cualquier módulo. `publish` (49),
   `set_key` (46), `get_key` (3) y `publish_system_alert` (7) son nombres
   importados en `model_manager.py`: **la E/S de Redis se queda en
   `model_manager.py`** y las piezas la reciben por hook, así que esos 105
   parches (incluida la fixture de `tests/core/vram_world.py:307-310`) no se
   tocan. Solo hay que redirigir dos: `resolve_worker_slots`
   (`tests/test_admission_layer.py:155` → `ocabra.core.request_tracker`) y
   `_VRAM_RELEASE_MAX_S` (`tests/core/test_split_rebalance.py:47` →
   `ocabra.core.vram_arbiter`). `ModelStatus` y `logger` se quedan donde están
   para lo que parchean.

Producción [C]: los privados que se van y se leen desde fuera ganan nombre
público en la pieza y se cambia el que llama, en el paso que los mueve:
`context_probe_service.py:606,728,730,736`, `backend_process_manager.py:238,268`,
`runtime_coordinator.py:757`, `api/internal/stats.py:300,307,419-420`. Los que
leen `_states`, `_gpu_manager`, `_load_in_progress`… siguen por el alias.

## Pasos

De menor a mayor riesgo. Cada paso es un commit (o una rama corta) que pasa la
suite entera con y sin Postgres, se puede integrar y desplegar solo y se puede
revertir solo. Ninguno sube versión ni changelog: no lo nota ningún cliente.

Para todos los pasos:

- **Antes**: `ruff check`, y los tests del área en este orden:
  `tests/core/test_vram_characterization.py` (45 tests, ~30 puntos de fallo
  por `await`) → los del área → la suite entera, de uno en uno y con límite
  de memoria (máquina compartida).
- **Revisión del traslado**: `git diff --color-moved=dimmed-zebra` y un script
  de un solo uso que compare el AST de cada método antes y después,
  normalizando solo `self.x` → `self._catalog.x` y similares. Cualquier otra
  diferencia se explica o se deshace.
- **En vivo** (tras desplegar, lo hace quien integra): `/health` con la versión
  nueva; `GET /ocabra/models` y `GET /ocabra/status` guardados antes y
  comparados después (salvo marcas de tiempo); un día de logs sin
  `AttributeError` ni `TypeError` nuevos (`docker compose logs api | grep -E
  "AttributeError|TypeError"`). Lo de cada paso va abajo. Nada de forzar
  cargas en las GPU de producción sin OK del usuario.

### Paso 0 — Tipos, cableado, hooks y guarda · ~300 líneas · riesgo muy bajo

- `ModelStatus`, `LoadPolicy`, `ModelState`, `ActiveRequest` (`:150-352`) y
  `_request_attribution` a `core/model_state.py`; `model_manager.py` los
  reexporta (48 imports en producción; 144/135/111 nombres importados de los tres primeros entre producción y tests
  [C] no se tocan).
- `ManagerWiring` y las propiedades `_gpu_manager`… con setter en la fachada.
- `ManagerHooks` construido en `__init__` (todavía sin nadie que lo use).
- `__setattr__` con `_MOVED` vacío.
- Tests hoy: todos. Caracterización previa: no hace falta.
- En vivo: lo general.

### Paso 1 — `ModelCatalog` · ~680 líneas · riesgo bajo

- G6 menos la E/S de Redis. `_canonical_runtime_model_id` pasa a
  `catalog.canonical_id` y `api/internal/stats.py:300,307` lo usa.
- Tests hoy: `test_model_manager.py` (83), `test_model_manager_config.py`,
  `core/test_model_deployments_db.py` y `_ops.py` (**requires_db**: hay que
  pasarlos con Postgres), `core/test_list_states_derived_filter.py`,
  `core/test_worker_suffix_sites.py`, `core/test_model_editor_backend.py`,
  `core/test_redis_state_cleanup.py`, `integrations/test_model_lifecycle.py`.
- Antes: comprobar que hay un test sin BD de `update_config` que conserva las
  claves internas de `extra_config` (el fallo de PATCH que borraba
  `model_path`); si no lo hay, escribirlo contra la fachada.
- En vivo: `/ocabra/models` idéntico; editar y guardar un modelo de prueba
  desde el panel (no uno de producción).

- **Hecho en 29c9dfa4.** Desviaciones:
  - `warm_template_capabilities` se queda en la fachada: usa la caché `_TEMPLATE_CAPS_BY_FILE` del módulo, que 4 tests parchean en `model_manager`.
  - Hook nuevo `delete_keys_with_prefix` (lo usa `delete_model`): E/S de Redis, parcheada en `model_manager` por `test_redis_state_cleanup`.
  - `_load_locks` sigue en la fachada hasta el paso 4; el catálogo recibe el mismo dict (nadie lo reasigna).
  - La fachada llama a privados del catálogo (`self.catalog._load_configs_from_db`…); solo se renombra lo que se lee fuera de `model_manager` (`canonical_id`).
  - `set_registry_metadata` → `update_config` e `is_default_deployment` → `default_backend_of` quedan dentro del catálogo: sustituir `mm.update_config` ya no intercepta esa llamada (hoy ningún test lo hace).
  - `api/internal/stats.py` no estaba formateado con ruff: solo cambian las dos líneas de `canonical_id`.

### Paso 2 — `RequestTracker` · ~590 líneas · riesgo bajo-medio

- G2 entero, con `_busy_watchdog` y su tarea. El `threading.Lock` se va con
  sus datos; ninguna sección cambia.
- Es el camino de **cada** petición: ni una indirección nueva dentro de
  `try_begin_request` / `end_request` aparte de la llamada del delegador.
- Tests hoy: `test_admission_layer.py` (21), `test_busy_timeout.py` (13),
  `core/test_fresh_load_grace.py` (8), `test_eviction_followup_grace.py` (5),
  `test_eviction_race.py`, `test_background_requests.py`, `test_privacy.py`,
  `core/test_model_manager_core_fixes.py`, `core/test_activity_card_metrics.py`,
  `core/test_dashboard_live_progress.py`, `core/test_worker_slots_resolution.py`.
- Antes: un test de contrato con una secuencia `try_begin_request` (con tope)
  → `claim_for_eviction` (se niega con peticiones y con gracia de recién
  cargado) → `rebind_request` → `end_request`, que fije `_in_flight`,
  reclamos, `_fresh_until`, `_served_since_load`, `_background_only` y
  `_went_idle_at` en cada paso. Hoy está repartido entre ficheros; uno solo
  que lo fije todo es la red de este paso.
- En vivo: el panel de peticiones (`live_feed`) y las cifras de
  `/ocabra/status`; una ráfaga por encima del tope sigue dando 429 con
  `Retry-After`.

- **Hecho**: contrato en 5a9ec4c9 (`tests/core/test_request_tracking_contract.py`), traslado en el commit siguiente. Desviaciones:
  - La carga, la descarga y el fondo siguen escribiendo `_fresh_until`, `_served_since_load` y `_background_only` por los alias, no por `on_loaded` / `take_served` / `mark_background_only`: así la fachada no cambia; los métodos se crean cuando se muevan la carga o el ejecutor.
  - `ENCODER_REQUEST_KINDS` va con `effective_inflight_cap` a `request_tracker.py`; `model_manager` lo reexporta.
  - `test_background_requests.py::test_begin_request_keeps_the_background_class_of_the_key` construye ahora un `RequestTracker` sin `__init__` (antes un `ModelManager`): `begin_request` llama a `try_begin_request` dentro del tracker.

### Paso 3 — `OllamaInventory` · ~450 líneas · riesgo bajo

- G3 entero.
- Tests hoy: `test_registry.py:975-1153` (6 de inventario),
  `test_model_manager.py:2444-2562` (4 de `_reconcile_ollama_state`),
  `core/test_model_editor_backend.py:767` (tope de `num_ctx`).
- Antes: **`_prepare_ollama_runtime_switch` (`:7083`) no tiene ningún test**
  [C]: escribir uno (cambio de runtime con el anterior ocupado / libre).
- En vivo: si el nodo tiene Ollama, la sincronización periódica sigue sin
  avisos `ollama_resident_model_unknown` nuevos y los modelos de Ollama
  aparecen igual en `/ocabra/models`.

- **Hecho**: test previo en 440aca62 (`tests/core/test_ollama_runtime_switch.py`, 5 casos, 8 de 8 mutaciones detectadas), traslado en el commit siguiente (9 métodos a `core/ollama_inventory.py`; AST idéntico tras normalizar `self.x`, `await` y `with` iguales por método). Desviaciones:
  - Recibe `load_locks` y `live_context_unsupported` (el mismo dict y el mismo set de la fachada) en vez de `ModelLocks` y `LiveContext`, que aún no existen; `sync_ollama_models` sigue haciendo `self._load_locks[id] = asyncio.Lock()` hasta el paso 4. Nadie reasigna ninguno de los dos [C].
  - Se construye en `__init__` justo después de `_live_context_unsupported` (lo necesita), no tras `RequestTracker`; el resto del `__init__` queda en el mismo orden.
  - `is_busy` va directo a `RequestTracker` (como dice «Qué recibe cada pieza»): sustituir `mm.is_busy` ya no intercepta la espera de `_prepare_ollama_runtime_switch`. Ningún test lo hacía en este camino (los 4 que lo sustituyen son de visión y del árbitro).
  - La fachada llama a los privados de la pieza (`self.ollama._reconcile_ollama_state` en `start` y la admisión, `self.ollama._prepare_ollama_runtime_switch` en la carga, y el hook `reconcile_ollama`); no se renombran porque nadie fuera de `model_manager` los lee.
  - Tests redirigidos a `mm.ollama`: 2 `patch.object` y 4 llamadas directas en `test_model_manager.py`, 1 asignación en `test_live_context.py`.
  - `model_manager.py` deja de importar `urlparse` y `build_model_ref` (ya sin usos; ningún test los parchea ahí). Los eventos de log salen del logger `ocabra.core.ollama_inventory`; el nombre del logger no se escribe en los logs.

### Paso 4 — Puertas y locks por modelo a `vram_arbiter.py` · ~220 líneas · riesgo medio

- G1: las tres reglas de rendición (`for_request`, `for_unload`,
  `for_resize`), `ModelLocks` (con dueño por tarea y reentrada) y `LoadBook`.
  `_load_model`, `unload`, `resize_context` llaman a `self._arbiter.…`.
- Pequeño pero es el corazón del argumento de no-interbloqueo: se mueve
  **literal**, sin “aprovechar” para simplificar.
- Tests hoy: `core/test_vram_arbiter.py` (17), `test_vram_arbiter_closures.py`
  (6), `test_vram_characterization.py` (45, con cancelación en cada `await`),
  `test_vram_waits.py` (7).
- Antes: un test que fije la reentrada del lock del modelo y el `abort_if` de
  `unload` (rinde con el modelo en LOADING bajo otro dueño) contra la
  fachada, si los de `test_vram_arbiter.py` no lo cubren ya [S: creo que sí
  en parte].
- En vivo: en logs, `model_unload_skipped` con `cause=vram_arbiter` y
  `vram_arbiter_lent` siguen apareciendo con la misma frecuencia que la
  semana anterior; ningún `LoadGateTimeoutError` nuevo.

### Paso 5 — `LiveContext` · ~390 líneas · riesgo medio

- G4. Lo que **decide** hacer sitio encogiendo (`_try_shrink_for_space` y
  compañía) no va aquí sino al ejecutor; aquí solo cambiar el contexto,
  medirlo y devolverlo (`_return_to_initial`, `_regrow_if_room`).
- `context_probe_service.py:606,728` pasa a `mm.live.worker_vram_by_gpu`.
- Tests hoy: `test_live_context.py` (50), `test_multi_gpu_reserve.py` (20),
  `test_vram_arbiter_closures.py`, `core/test_measured_vram_curve.py`,
  `test_context_probe_service.py`.
- Antes: nada nuevo [S: la cobertura de `resize_context` es amplia].
- En vivo: eventos `llama_cpp_live_context_changed` y el crecimiento al
  quedar inactivo; `POST /ocabra/models/{id}/context` sobre un worker de
  prueba solo con OK.

### Paso 6 — Ejecutor A: paso de expulsión, esperas, vigilante, whisper y visión · ~1.470 líneas · riesgo medio-alto

- De G5: candidatos, `_evict_one` y su drenado/gracia, `_evict_for_space`,
  `_evict_last_resort_for_space`, el vigilante, lecturas y esperas
  (`wait_for_vram_released`, `get_vram_free_snapshot`…), servicios en la GPU,
  `_try_shrink_for_space` y `_shrink_exactly`, whisper y visión, `grow_context_back`.
- Los dejo antes que la admisión porque la admisión los llama a todos y ellos
  no la llaman: tras este paso, `_admit_gpu_load` y `_assign_gpus_for_load`
  (aún en la fachada) llaman a `self.vram.…`.
- `backend_process_manager.py:268`, `context_probe_service.py:730,736` y
  `runtime_coordinator.py:757` pasan a nombres públicos de `mm.vram`.
- Es el paso con más tests que redirigir: 50 sustituciones en 8 ficheros
  (`test_live_context.py`, `test_multi_gpu_reserve.py`,
  `core/test_vram_arbiter.py`, `core/test_model_manager_core_fixes.py`,
  `test_eviction_race.py`, `test_load_failure_residency.py`,
  `test_backend_process_manager.py`, `test_model_manager.py`).
- Tests hoy: los de arriba + `test_vram_eviction.py` (9),
  `core/test_background_class_vram.py` (9), `test_eviction_followup_grace.py`,
  `test_transcriptions_un_audio.py`, `test_realtime_noise_and_vision_release.py`
  y la caracterización entera (whisper, visión, vigilante, `ensure_vram_free`).
- Antes: la caracterización cubre los pasos con el mundo falso; falta [S]
  uno que fije el registro de expulsiones (`_evicted_for` → fila de
  `model_unload_stats` con `evicted_for`) y la fase que ve el panel
  (`get_load_phase` → «esperando a que X libere la GPU»), que son lo que
  comparten con la fachada.
- En vivo: `pressure_eviction_attempt`, `whisper_room_made`,
  `vision_room_made`, `shrink_instead_of_evict` en logs; la fase del panel
  durante una expulsión; `GET /ocabra/stats/model-churn` sigue rellenando
  `evicted_for`.

### Paso 7 — Ejecutor B: admisión · ~1.090 líneas · riesgo alto

- `_admit_gpu_load`, `_admit_rebalancing_shards`, `_assign_gpus_for_load`,
  `_evict_cheap_then_shrink`, `_relieve_gpu_cheaply`,
  `_shrink_candidate_for_load`, `_raise_if_session_blocks`,
  `_session_held_on_gpu`, `ensure_vram_free`, `_reserve_for_service`,
  `_make_room_for_background`, `_background_load_gpu`, `_reload_cost_seconds`.
- `_load_model` llama a `self.vram.admit_gpu_load(...)` en el mismo sitio
  (`:3590`), dentro de la puerta, con los mismos argumentos.
- Tests hoy: `test_preset_placement.py`, `core/test_desktop_vram_admission.py`,
  `core/test_observed_vram.py`, `test_model_manager.py`,
  `test_grace_dynamic.py`, `core/test_split_rebalance.py`,
  `core/test_vram_arbiter.py`, la caracterización (GPU elegida, partida,
  preset por tarjeta, cascada forzada, plan imposible, pares).
  12 sustituciones que redirigir en 5 ficheros.
- Antes: un test de `_make_room_for_background` y uno de
  `GPUHeldBySessionError` si los de `test_background_requests.py` /
  `test_multi_gpu_reserve.py` no los fijan de punta a punta [S].
- En vivo: lo mismo que el paso 6 más `admission_stale_vram_reading` y
  `pressure_eviction_preflight_failed`; cargas que antes iban a una tarjeta
  siguen yendo a la misma (comparar `current_gpu` en `/ocabra/models`).

### Paso 8 — Limpieza · ~100 líneas · riesgo bajo

- Quitar `_MOVED` y el `__setattr__` cuando lleve una versión desplegada sin
  que salte (o dejarlo: es barato).
- Actualizar `docs/CONTRACTS.md` (§3 y §5.3 nombran `ModelManager._fresh_until`,
  `_served_since_load`, `_get_eviction_candidates`…), la cabecera de
  `vram_arbiter.py`, `vram-arbiter-plan.md` («Qué se movió y a dónde») y la
  REF-05 de la revisión.

## Qué queda fuera

- Sacar la carga (`_load_model` y sus etapas, ~1.300 líneas) y la descarga y
  variantes (~800) de la fachada: es lo que falta para las ~800 líneas de la
  revisión; propuesta aparte cuando esto esté desplegado.
- Cambiar quién lee `_states` desde fuera (8 módulos de producción) a la API
  pública: siguen por el alias.
- Lo que `vram-arbiter-plan.md` deja abierto y no es un traslado: la reserva de
  whisper del camino rápido sin árbitro, la publicación atrasada de hw-monitor
  y `services.py` reservando tras un abort.
- REF-04 (comparaciones por `backend_type`) y REF-20 (`extra_config`).

## Lo decidido

- Destino de las piezas (decidido por el usuario): ejecutores a
  `core/vram_arbiter.py`; salen `RequestTracker`, `OllamaInventory`,
  `LiveContext` y `ModelCatalog`; `ModelManager` queda como fachada.
  `vram_arbiter.py` llegará a ~3.200 líneas [C: 395 + 222 + 1.465 + 1.085].
  Si se prefiere, los pasos 6 y 7 pueden ir a un paquete `core/vram_arbiter/`
  con la misma interfaz; no cambia nada más del plan.
- Piezas con colaboradores explícitos y hooks de resolución tardía.
  Descartado: pasarles la fachada como «host» (el mismo acoplamiento con otro
  nombre); mixins (parten el fichero, pero el estado sigue sin dueño).
- La E/S de Redis se queda en `model_manager.py`. Descartado: moverla y
  redirigir 105 parches de test.
- Sin delegadores privados en la fachada, con guarda en `__setattr__`.
  Descartado: dejarlos (los parches dejarían de probar nada sin avisar).
- Alias de estado como propiedades. Descartado: reescribir ~300 sitios de
  test y 8 módulos en el mismo traslado.
- `_try_shrink_for_space` y `grow_context_back` van al ejecutor y no a
  `LiveContext`: deciden hacer sitio. Así no hay un ciclo `LiveContext` ↔
  ejecutor. Descartado: meterlo todo en `LiveContext` (ciclo).
- La proyección de llama-fit (`_project_llama_cpp_vram`,
  `_calibrate_after_load`, `_last_projection`) se queda con la carga.
- Orden de menor a mayor riesgo. Descartado: empezar por el ejecutor (más
  valor, pero necesita ya separadas las puertas, el contexto y las peticiones).

## Fallos vistos al leer

Ninguno confirmado. Lo que miré:

- `_acquire_model_load_lock` (`:716`) usa `asyncio.wait_for(lock.acquire())`
  aunque `acquire_lock_unless` dice evitarlo. Comprobado en el `asyncio` de
  producción (Python 3.11.18): si el timeout coincide con la adquisición,
  `wait_for` devuelve el resultado y el lock no se pierde. No es un fallo.
- `_prepare_ollama_runtime_switch` no tiene test: es un hueco, no un fallo; se
  cubre antes del paso 3.
