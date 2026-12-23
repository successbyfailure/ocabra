# Tarea vram-llamacpp#10: Lo que cambia la VRAM pasa entero por el árbitro (sacarlo de model_manager)

Lo que queda de REF-03 (`docs/tasks/vram-arbiter-plan.md`, «Lo que queda de
REF-03 y por qué»). Se hace **dentro** de deuda-codigo#2 (REF-05 paso 4), que
mueve los mismos métodos: el plan completo, con el mapa, el dueño de cada
estado, la resolución de los tests y la comprobación en vivo, está en
`docs/tareas/deuda-codigo/2-partir-model-manager-casi-8-000-lineas-en-piezas.md`.
Aquí solo va lo que toca a esta tarea.

## Qué cambia

Los ejecutores que REF-03 dejó en `ModelManager` (`core/model_manager.py` en
5cedde3c) pasan a `core/vram_arbiter.py`, junto al mutex y a los rankings que
ya están ahí:

- Puertas y reglas de rendición: `_acquire_load_gate` `:601`,
  `_try_load_gate` `:627`, `_arbiter_for_request` `:639`,
  `_arbiter_for_unload` `:6903`, `_arbiter_for_resize` `:6637`, y los locks
  por modelo (`_acquire_model_load_lock` `:679`, `_load_locks`,
  `_load_lock_owners`) como `ModelLocks`. Paso 4 del plan.
- Ejecutor (`VramExecutor`): `_evict_*` (`:1790`, `:1815`, `:1855`,
  `:5096`, `:6007`), `_try_shrink_for_space` `:5356` y los demás encogimientos,
  `make_room_for_whisper` `:5742`, `make_room_for_vision` `:6129`,
  `grow_context_back` `:6512`, el vigilante `_vram_watchdog` `:2059` y las
  esperas (`_wait_for_vram_released` `:5143`, `_wait_for_free_vram`). Paso 6.
- Admisión: `_admit_gpu_load` `:4278`, `_assign_gpus_for_load` `:4669`,
  `_admit_rebalancing_shards`, `ensure_vram_free` `:4046`,
  `_make_room_for_background` `:4180`. Paso 7.

`ModelManager` mantiene los métodos públicos como delegadores de una línea
(`ensure_vram_free`, `make_room_for_whisper`, `make_room_for_vision`,
`evict_for_whisper`, `grow_context_back`, `release_vision_by_reload`).

Comportamiento: **igual**. Mismos `await` en el mismo orden, el mismo orden de
locks (carga: modelo → árbitro; todo lo demás: árbitro → modelo), las mismas
esperas y topes. La red es la caracterización de la segunda fase
(`tests/core/test_vram_characterization.py`, 45 tests con un fallo y una
cancelación en cada `await` de una carga que expulsa), que se pasa antes y
después de cada paso.

## Cómo se comprueba

- La suite de backend entera con y sin Postgres tras cada uno de los pasos 4,
  6 y 7, con la caracterización la primera.
- `grep -nE "def (_admit_gpu_load|_assign_gpus_for_load|_evict_|_try_shrink_|make_room_for_|ensure_vram_free)" backend/ocabra/core/model_manager.py`
  solo devuelve los delegadores públicos.
- En vivo, tras desplegar cada paso: los eventos de expulsión, encogimiento,
  whisper y visión (`pressure_eviction_attempt`, `shrink_instead_of_evict`,
  `whisper_room_made`, `vision_room_made`, `vram_arbiter_lent`) siguen
  saliendo con la frecuencia de la semana anterior y no aparecen
  `AttributeError`/`TypeError` nuevos.

## Qué queda fuera

Lo que el plan del árbitro deja abierto y no es un traslado (cada uno, si se
hace, va en su propia tarea):

- La reserva de whisper del camino rápido (la tarjeta ya tenía hueco) se
  sigue escribiendo sin el árbitro.
- La publicación atrasada de hw-monitor puede pisar el refresco en vivo con
  una muestra anterior (solo puede mostrar menos libre).
- `api/internal/services.py` reserva tras un `ensure_vram_free` abortado.

## Lo decidido

- Va junto con deuda-codigo#2 porque los ejecutores comparten estado con el
  seguimiento de peticiones (reclamos, gracia de recién cargado), el contexto
  en vivo y la máquina de estados; moverlos antes que esas piezas obligaría a
  pasarles la fachada entera.
- Los ejecutores van en dos pasos (6: paso de expulsión, esperas, whisper,
  visión; 7: admisión) porque la admisión llama a todo lo del 6 y no al revés.
  Descartado: uno solo de ~2.500 líneas (imposible de revisar como traslado).
- Destino un solo fichero, como pidió el usuario: `vram_arbiter.py` acabará
  en ~3.200 líneas. Si se prefiere, un paquete `core/vram_arbiter/` con la
  misma interfaz; no cambia nada más.
