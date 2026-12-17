---
nombre: vram-llamacpp
objetivo: Que la VRAM proyectada coincida con la real y que llama.cpp reparta contexto y slots sin OOM
prioridad: P1
estado: activa
creada: 2026-12-17
siguiente: 12
---

- [ ] #8 Reserva de VRAM para whisper con diarización junto al LLM grande
  - estado: borrador
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Contexto máximo medido y reserva para whisper
  - actualizada: 2026-11-11
- [ ] #9 Cuestiones abiertas del plan de KV elástica
  - estado: borrador
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Cuestiones abiertas
  - actualizada: 2026-12-17
- [ ] #10 Árbitro VRAM: lo que queda de REF-03 (con REF-05 paso 4)
  - ref: docs/tasks/vram-arbiter-plan.md#Lo que queda de REF-03 y por qué
  - actualizada: 2026-11-19
- [ ] #11 Reserva de services.py tras abortar un arranque
  - estado: borrador
  - ref: docs/tasks/vram-arbiter-plan.md#Fuera de alcance de la primera versión
  - actualizada: 2026-11-19

## #1 KV elástica y paralelismo dinámico en llama.cpp (Bloque 22)
- ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fases de trabajo
- nota: Pool fijo, admisión, UI, canary y recreación de contexto hechos (0.65–0.68.3)

- [ ] #2 Fase 0: barrido de capacidad oportunista de los presets restantes
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Barrido de capacidad oportunista
  - actualizada: 2026-11-11
- [ ] #3 Fase 2: tokenización exacta antes de cargar (hoy estimación)
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 2 WeightedSlotGate
  - actualizada: 2026-11-11
- [ ] #4 Fase 3: soak largo en producción
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 3 Corrección y rendimiento
  - actualizada: 2026-11-11
- [ ] #5 Fase 4: observabilidad upstreamable
  - estado: borrador
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 4 Observabilidad upstreamable
  - actualizada: 2026-11-11
- [ ] #6 Fase 7: contribuciones upstream
  - estado: borrador
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 7 Despliegue y upstream
  - actualizada: 2026-11-11
- [x] #7 Fase 5: recreación de contexto conservando pesos
  - estado: descartada
  - nota: Hecha en 0.65–0.68.3 (orquestación automática)
  - ref: docs/tasks/llama-cpp-elastic-kv-plan.md#Fase 5 Recreación de contexto conservando pesos
  - actualizada: 2026-11-11
