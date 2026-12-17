---
nombre: deuda-codigo
objetivo: Reestructuración y deuda técnica pendiente de la revisión del 16/11
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 25
---

- [ ] #9 INF-10 · Valores por defecto contradictorios (vLLM, diffusers)
  - ref: docs/REVISION-2026-11-16.md#Infraestructura y calidad
  - actualizada: 2026-11-16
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
  - ref: docs/REVISION-2026-11-16.md#Ficheros y directorios a borrar
  - actualizada: 2026-11-16
- [x] #24 DUP-07 / DUP-10
  - estado: descartada
  - nota: Duplicación intencionada, se deja así
  - ref: docs/REVISION-2026-11-16.md#Duplicación que ha derivado
  - actualizada: 2026-11-19

## #1 Reestructuración (Parte 3 de la revisión)
- ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
- nota: REF-01..15 hechas; quedan las de abajo

- [ ] #2 REF-05 paso 4: terminar de trocear model_manager
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-19
- [ ] #3 REF-16 · Frontend: un único patrón de carga de datos
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-16
- [ ] #4 REF-17 · Frontend: tipos generados desde OpenAPI
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-16
- [ ] #5 REF-19 · Otras clases-dios (RealtimeSession, ServiceManager, BackendInstaller…)
  - estado: borrador
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-16
- [ ] #6 REF-20 · extra_config como cajón de sastre
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-11-16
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
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-11-16
- [ ] #13 TST-02 · Integración con Postgres y Redis efímeros en el núcleo
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-11-16
- [ ] #14 TST-03 · Módulos sin test
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-11-16
- [ ] #15 TST-04 · Tests del frontend (13 de 23 páginas sin test)
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-11-16
- [ ] #16 TST-05 · Test de invariante de la matriz de endpoints
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-11-16
