---
nombre: vram-llamacpp
objetivo: Que la VRAM proyectada coincida con la real y que llama.cpp reparta contexto y slots sin OOM
prioridad: P1
estado: activa
creada: 2026-12-17
siguiente: 12
---

- [x] #8 Reserva de VRAM para whisper con diarización junto al LLM grande
  - nota: Hecho (0.70.6 a0dcb01f, c76dbb27): make_room_for_whisper(diarize=) suma whisper_diarization_extra_mb=3400 y descarga el diarizador ocioso; se optó por encoger al llegar en vez de reservar más.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Contexto máximo medido y reserva para whisper
  - hecho: 2026-12-17
  - actualizada: 2026-12-17
- [ ] #9 Cuestiones abiertas del plan de KV elástica
  - estado: borrador
  - porque: Quedan dudas de diseño (penalización de la KV unificada, umbral para pasar a dos GPU…) que condicionan las fases siguientes.
  - nota: Respondidas en la práctica: MTP se reconstruye conservando el borrador, mmproj sigue activo al recrear, margen vram_buffer_mb. Siguen abiertas: penalización de la KV unificada a un usuario único, estabilidad de la ocupación para admisión, umbral de espera para pasar a dos GPU, qué aceptaría upstream.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Cuestiones abiertas
  - actualizada: 2026-12-20
- [ ] #10 Árbitro VRAM: lo que queda de REF-03 (con REF-05 paso 4)
  - porque: Lo que cambia la VRAM sigue repartido dentro de model_manager; moverlo al árbitro lo hace más fácil de seguir.
  - ref: docs/tasks/vram-arbiter-plan.md#Lo que queda de REF-03 y por qué
  - actualizada: 2026-12-20
- [ ] #11 Reserva de services.py tras abortar un arranque
  - estado: borrador
  - porque: Un servicio reserva VRAM aunque su arranque se haya abortado, y esa memoria queda bloqueada.
  - ref: docs/tasks/vram-arbiter-plan.md#Fuera de alcance de la primera versión
  - actualizada: 2026-12-20

## #1 KV elástica y paralelismo dinámico en llama.cpp (Bloque 22)
- porque: Aprovechar la VRAM con llama.cpp ajustando contexto y slots en marcha en vez de reservar el máximo fijo.
- ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fases de trabajo
- nota: Pool fijo, admisión, UI, canary y recreación de contexto hechos (0.65–0.68.3)

- [ ] #2 Fase 0: barrido de capacidad oportunista de los presets restantes
  - porque: Los presets sin barrer usan capacidades estimadas, no medidas.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Barrido de capacidad oportunista
  - actualizada: 2026-12-20
- [ ] #3 Fase 2: tokenización exacta antes de cargar (hoy estimación)
  - porque: Antes de cargar el presupuesto de tokens se estima: un error admite peticiones que no caben o rechaza las que sí.
  - nota: Parcial (v0.51): conteo exacto con /apply-template + /tokenize si hay un runtime del mismo modelo cargado (runtime_coordinator.py:214). Falta el caso antes de cargar (sigue estimate_request_token_budget).
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 2 WeightedSlotGate
  - actualizada: 2026-12-20
- [ ] #4 Fase 3: soak largo en producción
  - porque: Comprobar en producción, durante días, que la KV elástica ni pierde memoria ni da OOM.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 3 Corrección y rendimiento
  - actualizada: 2026-12-20
- [ ] #5 Fase 4: observabilidad upstreamable
  - estado: borrador
  - porque: Métricas de ocupación de KV y slots que upstream pueda aceptar.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 4 Observabilidad upstreamable
  - actualizada: 2026-12-20
- [ ] #6 Fase 7: contribuciones upstream
  - estado: borrador
  - porque: Subir a llama.cpp lo que sirva a todos para no mantenerlo solo en el fork.
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 7 Despliegue y upstream
  - actualizada: 2026-12-20
- [x] #7 Fase 5: recreación de contexto conservando pesos
  - estado: descartada
  - nota: Hecha en 0.65–0.68.3 (orquestación automática)
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 5 Recreación de contexto conservando pesos
  - actualizada: 2026-11-11
