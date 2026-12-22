---
nombre: vram-llamacpp
objetivo: Que la VRAM proyectada coincida con la real y que llama.cpp reparta contexto y slots sin OOM
prioridad: P1
estado: activa
creada: 2026-12-17
siguiente: 13
---

- [x] #8 Reserva de VRAM para whisper con diarización junto al LLM grande
  - nota: Hecho (0.70.6 a0dcb01f, c76dbb27): make_room_for_whisper(diarize=) suma whisper_diarization_extra_mb=3400 y descarga el diarizador ocioso; se optó por encoger al llegar en vez de reservar más.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Contexto máximo medido y reserva para whisper
  - hecho: 2026-12-17
  - actualizada: 2026-12-17
- [ ] #9 Resolver las dudas de diseño que quedan en la KV elástica de llama.cpp
  - estado: borrador
  - complejidad: media
  - porque: Quedan dudas de diseño (penalización de la KV unificada, umbral para pasar a dos GPU…) que condicionan las fases siguientes.
  - nota: Respondidas en la práctica: MTP se reconstruye conservando el borrador, mmproj sigue activo al recrear, margen vram_buffer_mb. Siguen abiertas: penalización de la KV unificada a un usuario único, estabilidad de la ocupación para admisión, umbral de espera para pasar a dos GPU, qué aceptaría upstream.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Cuestiones abiertas
  - actualizada: 2026-12-22
- [ ] #10 Lo que cambia la VRAM pasa entero por el árbitro (sacarlo de model_manager)
  - complejidad: alta
  - porque: Lo que cambia la VRAM sigue repartido dentro de model_manager; moverlo al árbitro lo hace más fácil de seguir.
  - nota: Lo que queda de REF-03; se hace junto con deuda-codigo#2 (REF-05 paso 4, trocear model_manager), que mueve los mismos ejecutores.
  - ref: docs/tasks/vram-arbiter-plan.md#Lo que queda de REF-03 y por qué
  - actualizada: 2026-12-22
- [ ] #11 La VRAM reservada por un servicio cuyo arranque falla se libera al momento
  - estado: borrador
  - complejidad: baja
  - porque: Un servicio reserva VRAM aunque su arranque se haya abortado, y esa memoria queda bloqueada.
  - nota: Parcial: con el contenedor parado, el health check la libera (service_manager.py:421-435); si el contenedor sigue vivo y el arranque falla, dura hasta caducar a los 1200 s (:54, :753-765).
  - ref: docs/tasks/vram-arbiter-plan.md#Fuera de alcance de la primera versión
  - actualizada: 2026-12-22

## #1 KV elástica y paralelismo dinámico en llama.cpp (Bloque 22)
- porque: Aprovechar la VRAM con llama.cpp ajustando contexto y slots en marcha en vez de reservar el máximo fijo.
- ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fases de trabajo
- nota: Pool fijo, admisión, UI, canary y recreación de contexto hechos (0.65–0.68.3)

- [ ] #2 Medir la capacidad real de los presets de llama.cpp que aún usan una estimada
  - complejidad: media
  - porque: Los presets sin barrer usan capacidades estimadas, no medidas.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Barrido de capacidad oportunista
  - actualizada: 2026-12-22
- [ ] #3 Contar los tokens exactos de una petición antes de cargar el modelo
  - complejidad: media
  - porque: Antes de cargar el presupuesto de tokens se estima: un error admite peticiones que no caben o rechaza las que sí.
  - nota: Parcial (v0.51): conteo exacto con /apply-template + /tokenize si hay un runtime del mismo modelo cargado. Falta el caso antes de cargar: sigue estimate_request_token_budget (runtime_coordinator.py:300, :860).
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 2 WeightedSlotGate
  - actualizada: 2026-12-22
- [ ] #4 Dejar días la KV elástica en producción y comprobar que no pierde memoria ni da OOM
  - complejidad: media
  - porque: Comprobar en producción, durante días, que la KV elástica ni pierde memoria ni da OOM.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 3 Corrección y rendimiento
  - actualizada: 2026-12-22
- [ ] #5 Métricas de ocupación de la KV y de los slots que llama.cpp upstream pueda aceptar
  - complejidad: media
  - porque: Sin métricas de ocupación no se ve si la KV elástica aprovecha la VRAM; si las acepta upstream dejamos de mantenerlas sólo en el fork.
  - espera: #12
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 4 Observabilidad upstreamable
  - actualizada: 2026-12-22
- [ ] #6 Proponer a llama.cpp upstream lo que sirva a todos de la KV elástica
  - complejidad: alta
  - porque: Lo que sólo vive en el fork hay que rehacerlo en cada merge de upstream; lo que acepte llama.cpp deja de costarnos.
  - espera: #5
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 7 Despliegue y upstream
  - actualizada: 2026-12-22
- [x] #7 Fase 5: recreación de contexto conservando pesos
  - estado: descartada
  - nota: Hecha en 0.65–0.68.3 (orquestación automática)
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 5 Recreación de contexto conservando pesos
  - actualizada: 2026-11-11
- [ ] #12 Abrir en llama.cpp la discusión sobre métricas de ocupación de la KV y de los slots
  - tipo: accion
  - porque: La política de llama.cpp pide que la discusión previa y los PRs los abra y firme una persona; sin ella no se puede proponer nada upstream.
  - nota: El agente prepara el texto (semántica de capacidad, ocupación y reserva, y las discusiones relacionadas ya localizadas); tú lo revisas y lo publicas con tu cuenta. Los PRs posteriores (vram-llamacpp#6) también los abres tú.
  - donde: GitHub de llama.cpp (ggml-org/llama.cpp)
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 4 Observabilidad upstreamable
  - actualizada: 2026-12-22
