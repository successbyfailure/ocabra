---
nombre: deuda-codigo
objetivo: Reestructuración y deuda técnica pendiente de la revisión del 16/11
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 25
---

- [ ] #9 INF-10 · Valores por defecto contradictorios (vLLM, diffusers)
  - porque: Valores por defecto distintos en código, compose y documentación hacen que el comportamiento dependa de dónde se mire.
  - nota: Parcial (b591cf7a): vLLM y diffusers ya coinciden entre config.py, compose y config-reference. Faltan los defaults propios de diffusers_worker.py (sin efecto práctico), 11 getattr(settings,...,default) y pools fijos (database pool 30, redis 200).
  - ref: docs/REVISION-2026-11-16.md#Infraestructura y calidad
  - actualizada: 2026-12-20
- [ ] #10 INF-15 · settings se muta en caliente
  - porque: Quien copió un ajuste al arrancar no ve el cambio que se haga después desde el panel.
  - ref: docs/REVISION-2026-11-16.md#Infraestructura y calidad
  - actualizada: 2026-12-20
- [ ] #17 images-edits D-4: openai_audio_max_part_size_mb sin Field
  - porque: La setting no se valida y acepta valores absurdos; es trivial igualarla a la de imágenes.
  - ref: docs/tasks/images-edits-plan.md#D-4
  - actualizada: 2026-12-20
- [ ] #18 images-edits D-2: from_pipe() + cpu_offload sin validar
  - estado: borrador
  - porque: Con offload activo, derivar img2img o inpainting de la pipeline base puede duplicar memoria o fallar, y nunca se ha probado.
  - ref: docs/tasks/images-edits-plan.md#D-2
  - actualizada: 2026-12-20
- [ ] #19 images-edits D-6: user no se reenvía al worker
  - estado: borrador
  - porque: Sin reenviar el campo user no se puede auditar ni repartir el coste por usuario final.
  - ref: docs/tasks/images-edits-plan.md#D-6
  - actualizada: 2026-12-20
- [ ] #20 images-edits D-7: validación de tamaño/formato antes de enviar
  - estado: borrador
  - porque: Rechazar al momento imágenes que el worker no podrá procesar, en vez de fallar después de enviarlas.
  - ref: docs/tasks/images-edits-plan.md#D-7
  - actualizada: 2026-12-20
- [ ] #21 images-edits D-8: la caché de pipelines no se invalida al recargar el modelo base
  - estado: borrador
  - porque: Si algún día se recarga en caliente el modelo base, las pipelines derivadas seguirían usando el viejo.
  - ref: docs/tasks/images-edits-plan.md#D-8
  - actualizada: 2026-12-20
- [x] #22 images-edits D-1/D-3/D-5: timeout fijo, streaming de federación inline, tests de streaming
  - estado: descartada
  - nota: Resueltos por REF-01 (pipeline único) y los timeouts por backend
  - ref: docs/tasks/images-edits-plan.md#D-1
  - actualizada: 2026-11-16
- [ ] #23 Ficheros y directorios a borrar
  - estado: borrador
  - porque: Ficheros muertos, 82 ramas locales y 37 worktrees estorban al buscar y confunden a otras sesiones.
  - nota: Parcial: casi todo borrado. Quedan caddy/services/index.html, workers/ raíz (solo __pycache__), backends «a decidir» (sglang, tensorrt_llm, voxtral, tts, chatterbox, vibeasr, bitnet) y se han vuelto a acumular 82 ramas locales y 37 worktrees.
  - ref: docs/REVISION-2026-11-16.md#Ficheros y directorios a borrar
  - actualizada: 2026-12-20
- [x] #24 DUP-07 / DUP-10
  - estado: descartada
  - nota: Duplicación intencionada, se deja así
  - ref: docs/REVISION-2026-11-16.md#Duplicación que ha derivado
  - actualizada: 2026-11-19

## #1 Reestructuración (Parte 3 de la revisión)
- porque: Hacer el código más fácil de cambiar sin romper otras partes: clases enormes y patrones repetidos.
- ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
- nota: REF-01..15 hechas; quedan las de abajo

- [ ] #2 REF-05 paso 4: terminar de trocear model_manager
  - porque: model_manager ya pasa de 8.000 líneas; cada cambio en él es arriesgado y difícil de revisar.
  - nota: Ha empeorado: model_manager.py 7.993 líneas (ModelManager 197 métodos) frente a 6.201.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20
- [ ] #3 REF-16 · Frontend: un único patrón de carga de datos
  - porque: Seis maneras distintas de cargar datos en el frontend dan pantallas desactualizadas y peticiones repetidas.
  - nota: Mínimo: usePolling existe (90fa29e8) pero solo lo usa Stats; 36 .tsx con setInterval, 12 api.models.list().
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20
- [ ] #4 REF-17 · Frontend: tipos generados desde OpenAPI
  - porque: Los tipos del frontend se escriben a mano y se desincronizan de lo que devuelve la API.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20
- [ ] #5 REF-19 · Otras clases-dios (RealtimeSession, ServiceManager, BackendInstaller…)
  - estado: borrador
  - porque: Otras clases de miles de líneas (Realtime, servicios, instalador, federación) son difíciles de cambiar sin romper algo.
  - nota: Han crecido: RealtimeSession 4.093 líneas/92 métodos, FederationManager 1.250, BackendInstaller 1.182, ServiceManager 1.158, ProfileRegistry 1.065.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20
- [ ] #6 REF-20 · extra_config como cajón de sastre
  - porque: Mientras se lea extra_config en vez de las columnas, el mismo dato vive en dos sitios y puede divergir.
  - nota: Parcial: columnas promovidas + promoted_columns_from_extra_config. Falta que los lectores usen las columnas (~32 lecturas de extra_config) y borrar esas claves.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20
- [ ] #7 REF-10: retirar el campo detail mantenido por compatibilidad
  - estado: borrador
  - porque: El campo detail se mantiene duplicado solo por compatibilidad; quitarlo simplifica el formato de error (cambio visible para clientes).
  - nota: Cambio visible para clientes: changelog con Acción
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20
- [ ] #8 REF-02: deuda de logs del helper de procesos
  - estado: borrador
  - porque: Los ~14 motores principales no guardan logs persistentes ni comparten su lectura; cuando uno falla cuesta ver por qué.
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-20

## #11 Tests (TST-01..05)
- porque: Que los tests den confianza de verdad: ordenados, con BD y Redis reales y cubriendo lo que hoy no se prueba.
- ref: docs/REVISION-2026-11-16.md#Tests

- [ ] #12 TST-01 · Organizar tests/ espejando ocabra/
  - estado: borrador
  - porque: Con unos 200 ficheros en la raíz de tests/ y sin criterio, cuesta encontrar los tests de cada módulo.
  - nota: Ha empeorado: 203 test_*.py en la raíz de tests/ y 99 en core/.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-20
- [ ] #13 TST-02 · Integración con Postgres y Redis efímeros en el núcleo
  - porque: El núcleo se prueba casi solo con mocks; con Postgres y Redis reales saldrían fallos que hoy pasan.
  - nota: Parcial: Postgres real con marker requires_db (30 ficheros) y servicio en CI. Falta Redis real (solo _FakeRedis) e integración de auth y scheduler.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-20
- [ ] #14 TST-03 · Módulos sin test
  - porque: Hay módulos en producción sin ningún test.
  - nota: Parcial: ya tienen test services, estimate, sessions, files, cost_calculator, chat_glue. Faltan logical_models.py, piper_backend.py y tests propios de mageflow/flashvsr/upscaler.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-20
- [ ] #15 TST-04 · Tests del frontend (13 de 23 páginas sin test)
  - porque: Unas 10 páginas del frontend no tienen test: una regresión ahí no se ve hasta producción.
  - nota: Parcial: ~10 de 24 páginas sin test (ApiKeys, Batches, Federation, Routers, Services, Sessions, Stats, Training?, TrtllmEngines, Users); e2e borrado.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-20
- [ ] #16 TST-05 · Test de invariante de la matriz de endpoints
  - porque: Un test por endpoint de permisos, federación, routers y errores evitaría que un endpoint nuevo se salte una regla.
  - ref: docs/REVISION-2026-11-16.md#Tests
  - actualizada: 2026-12-20
