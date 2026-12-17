---
nombre: deuda-codigo
objetivo: Reestructuración y deuda técnica pendiente de la revisión del 16/11
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 25
---

- [ ] #9 INF-10 · Valores por defecto contradictorios (vLLM, diffusers)
  - nota: Parcial (b591cf7a): vLLM y diffusers ya coinciden entre config.py, compose y config-reference. Faltan los defaults propios de diffusers_worker.py (sin efecto práctico), 11 getattr(settings,...,default) y pools fijos (database pool 30, redis 200).
  - ref: docs/REVISION-2026-11-16.md#Infraestructura y calidad
  - actualizada: 2026-12-17
- [ ] #10 INF-15 · settings se muta en caliente
  - ref: docs/REVISION-2026-11-16.md#Infraestructura y calidad
  - actualizada: 2026-11-16
- [ ] #17 images-edits D-4: openai_audio_max_part_size_mb sin Field
  - ref: docs/tasks/images-edits-plan.md#D-4
  - actualizada: 2026-11-16
- [ ] #18 images-edits D-2: from_pipe() + cpu_offload sin validar
  - estado: borrador
  - ref: docs/tasks/images-edits-plan.md#D-2
  - actualizada: 2026-11-16
- [ ] #19 images-edits D-6: user no se reenvía al worker
  - estado: borrador
  - ref: docs/tasks/images-edits-plan.md#D-6
  - actualizada: 2026-11-16
- [ ] #20 images-edits D-7: validación de tamaño/formato antes de enviar
  - estado: borrador
  - ref: docs/tasks/images-edits-plan.md#D-7
  - actualizada: 2026-11-16
- [ ] #21 images-edits D-8: la caché de pipelines no se invalida al recargar el modelo base
  - estado: borrador
  - ref: docs/tasks/images-edits-plan.md#D-8
  - actualizada: 2026-11-16
- [x] #22 images-edits D-1/D-3/D-5: timeout fijo, streaming de federación inline, tests de streaming
  - estado: descartada
  - nota: Resueltos por REF-01 (pipeline único) y los timeouts por backend
  - ref: docs/tasks/images-edits-plan.md#D-1
  - actualizada: 2026-11-16
- [ ] #23 Ficheros y directorios a borrar
  - estado: borrador
  - nota: Parcial: casi todo borrado. Quedan caddy/services/index.html, workers/ raíz (solo __pycache__), backends «a decidir» (sglang, tensorrt_llm, voxtral, tts, chatterbox, vibeasr, bitnet) y se han vuelto a acumular 82 ramas locales y 37 worktrees.
  - ref: docs/REVISION-2026-11-16.md#Ficheros y directorios a borrar
  - actualizada: 2026-12-17
- [x] #24 DUP-07 / DUP-10
  - estado: descartada
  - nota: Duplicación intencionada, se deja así
  - ref: docs/REVISION-2026-11-16.md#Duplicación que ha derivado
  - actualizada: 2026-11-19

## #1 Reestructuración (Parte 3 de la revisión)
- ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
- nota: REF-01..15 hechas; quedan las de abajo

- [ ] #2 REF-05 paso 4: terminar de trocear model_manager
  - nota: Ha empeorado: model_manager.py 7.993 líneas (ModelManager 197 métodos) frente a 6.201.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-17
- [ ] #3 REF-16 · Frontend: un único patrón de carga de datos
  - nota: Mínimo: usePolling existe (90fa29e8) pero solo lo usa Stats; 36 .tsx con setInterval, 12 api.models.list().
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-17
- [ ] #4 REF-17 · Frontend: tipos generados desde OpenAPI
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-16
- [ ] #5 REF-19 · Otras clases-dios (RealtimeSession, ServiceManager, BackendInstaller…)
  - estado: borrador
  - nota: Han crecido: RealtimeSession 4.093 líneas/92 métodos, FederationManager 1.250, BackendInstaller 1.182, ServiceManager 1.158, ProfileRegistry 1.065.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-17
- [ ] #6 REF-20 · extra_config como cajón de sastre
  - nota: Parcial: columnas promovidas + promoted_columns_from_extra_config. Falta que los lectores usen las columnas (~32 lecturas de extra_config) y borrar esas claves.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-17
- [ ] #7 REF-10: retirar el campo detail mantenido por compatibilidad
  - estado: borrador
  - nota: Cambio visible para clientes: changelog con Acción
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-20
- [ ] #8 REF-02: deuda de logs del helper de procesos
  - estado: borrador
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-19

## #11 Tests (TST-01..05)
- ref: docs/REVISION-2026-11-16.md#Tests

- [ ] #12 TST-01 · Organizar tests/ espejando ocabra/
  - estado: borrador
  - nota: Ha empeorado: 203 test_*.py en la raíz de tests/ y 99 en core/.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-17
- [ ] #13 TST-02 · Integración con Postgres y Redis efímeros en el núcleo
  - nota: Parcial: Postgres real con marker requires_db (30 ficheros) y servicio en CI. Falta Redis real (solo _FakeRedis) e integración de auth y scheduler.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-17
- [ ] #14 TST-03 · Módulos sin test
  - nota: Parcial: ya tienen test services, estimate, sessions, files, cost_calculator, chat_glue. Faltan logical_models.py, piper_backend.py y tests propios de mageflow/flashvsr/upscaler.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-17
- [ ] #15 TST-04 · Tests del frontend (13 de 23 páginas sin test)
  - nota: Parcial: ~10 de 24 páginas sin test (ApiKeys, Batches, Federation, Routers, Services, Sessions, Stats, Training?, TrtllmEngines, Users); e2e borrado.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-17
- [ ] #16 TST-05 · Test de invariante de la matriz de endpoints
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-11-16
