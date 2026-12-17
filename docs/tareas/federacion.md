---
nombre: federacion
objetivo: Reparto entre nodos con coste real (evicción, capacidad) y túnel robusto
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 14
---

- [ ] #7 Esquinas del reparto: coste de expulsar, ping-pong, reintento en otro nodo, respaldo local caro, routers federados, nodos de pago
  - estado: borrador
  - nota: Mínimo: estrategia prefer con fallback=false y excluir pods con benchmark. Falta reintento en otro peer, coste de evicción, anti ping-pong, routers federados y nodos de pago.
  - ref: docs/tasks/cloud-storage-privacy-plan.md#4. Esquinas
  - actualizada: 2026-12-17
- [ ] #8 Túnel: trama BYE al salir un nodo
  - estado: borrador
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-11-16
- [ ] #9 Túnel: contrapresión por stream (hoy un stream lento bloquea el socket)
  - estado: borrador
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-11-16
- [ ] #10 Túnel: TTL de saltos para reenvío en enjambres de más de 2 nodos
  - estado: borrador
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-11-16
- [ ] #11 Panel remoto con eventos en vivo (hoy sondea cada 5 s)
  - estado: borrador
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Ronda 1, cierre
  - actualizada: 2026-11-16
- [ ] #12 Precarga en pods de modelos que no sean llama.cpp
  - estado: borrador
  - nota: Parcial: ya se precargan diffusers y Ollama (core/cloud/preload.py REPLICABLE_BACKENDS). Falta vLLM, whisper, TTS y el resto.
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Ronda 1, cierre
  - actualizada: 2026-12-17
- [x] #13 El heartbeat lista todos los modelos cargados
  - estado: descartada
  - nota: Ya lo filtra federation_rules (Mi servidor, mis reglas)
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-11-16

## #1 Modernización de la federación (huecos 1–5)
- ref: docs/tasks/federation-modernizacion-plan.md
- nota: Estrategias de reparto ya en 0.97.0; quedan los huecos y las decisiones del usuario

- [ ] #2 Hueco 1: sesgo local absoluto o ponderado
  - estado: bloqueada
  - nota: Decisión del usuario pendiente (decisiones 1)
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 1
  - actualizada: 2026-11-16
- [ ] #3 Hueco 2: coste de evicción en el reparto
  - estado: borrador
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 2
  - actualizada: 2026-11-16
- [ ] #4 Hueco 3: el heartbeat publica capacidad real (paralelismo, huecos libres)
  - estado: borrador
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 3
  - actualizada: 2026-11-16
- [ ] #5 Hueco 4: supuestos que rompe un equipo de memoria unificada
  - estado: borrador
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 4
  - actualizada: 2026-11-16
- [ ] #6 Hueco 5: realtime y batches federados
  - estado: bloqueada
  - nota: Decisión del usuario pendiente (decisiones 3 y 4): ¿relay de WebSocket? ¿batches locales?
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 5
  - actualizada: 2026-11-16
