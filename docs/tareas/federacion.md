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
  - porque: Sin estas reglas el reparto puede expulsar un modelo en uso habiendo un pod ocioso, o hacer ping-pong entre dos clientes.
  - nota: Mínimo: estrategia prefer con fallback=false y excluir pods con benchmark. Falta reintento en otro peer, coste de evicción, anti ping-pong, routers federados y nodos de pago.
  - ref: docs/tasks/cloud-storage-privacy-plan.md#4. Esquinas
  - actualizada: 2026-12-20
- [ ] #8 Túnel: trama BYE al salir un nodo
  - estado: borrador
  - porque: Si un nodo se va, el otro no se entera hasta que cae el túnel: lo ve desconectado, no retirado.
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-12-20
- [ ] #9 Túnel: contrapresión por stream (hoy un stream lento bloquea el socket)
  - estado: borrador
  - porque: Un stream lento llena su cola y bloquea el túnel entero para las demás peticiones.
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-12-20
- [ ] #10 Túnel: TTL de saltos para reenvío en enjambres de más de 2 nodos
  - estado: borrador
  - porque: Hoy una petición no salta a un tercer nodo; con más de dos nodos haría falta reenvío con límite de saltos.
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-12-20
- [ ] #11 Panel remoto con eventos en vivo (hoy sondea cada 5 s)
  - estado: borrador
  - porque: El panel remoto se refresca cada 5 s en vez de al momento.
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Ronda 1, cierre
  - actualizada: 2026-12-20
- [ ] #12 Precarga en pods de modelos que no sean llama.cpp
  - estado: borrador
  - porque: Los pods solo pueden llevar modelos de algunos backends; el resto no se puede usar en la nube sin montarlo a mano.
  - nota: Parcial: ya se precargan diffusers, Ollama y comfyui_video (LTX-2.5, desde 0.213.0; core/cloud/preload.py REPLICABLE_BACKENDS). Falta vLLM, whisper, TTS y el resto.
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Ronda 1, cierre
  - actualizada: 2026-12-20
- [x] #13 El heartbeat lista todos los modelos cargados
  - estado: descartada
  - nota: Ya lo filtra federation_rules (Mi servidor, mis reglas)
  - ref: docs/tasks/federation-tunnel-runpod-plan.md#Deuda / pendiente
  - actualizada: 2026-11-16

## #1 Modernización de la federación (huecos 1–5)
- porque: Que el reparto entre nodos tenga en cuenta el coste real (expulsar modelos, capacidad) y no solo la carga del momento.
- ref: docs/tasks/federation-modernizacion-plan.md
- nota: Estrategias de reparto ya en 0.97.0; quedan los huecos y las decisiones del usuario

- [ ] #2 Hueco 1: sesgo local absoluto o ponderado
  - porque: El código dice que el nodo local tiene un sesgo de -5, pero en la práctica gana siempre: el código y su documentación engañan.
  - espera: decisión del usuario: sesgo local absoluto o ponderado (decisiones 1)
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 1
  - actualizada: 2026-12-20
- [ ] #3 Hueco 2: coste de evicción en el reparto
  - estado: borrador
  - porque: Hoy una carga en frío aquí puede expulsar un modelo en uso aunque un peer tenga el pedido caliente.
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 2
  - actualizada: 2026-12-20
- [ ] #4 Hueco 3: el heartbeat publica capacidad real (paralelismo, huecos libres)
  - estado: borrador
  - porque: El reparto no conoce el paralelismo ni los huecos libres de cada peer: ese campo llega siempre vacío.
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 3
  - actualizada: 2026-12-20
- [ ] #5 Hueco 4: supuestos que rompe un equipo de memoria unificada
  - estado: borrador
  - porque: Un equipo de memoria unificada (Apple, Strix Halo, DGX Spark) no encaja en las cifras de VRAM por tarjeta del heartbeat.
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 4
  - actualizada: 2026-12-20
- [ ] #6 Hueco 5: realtime y batches federados
  - porque: Realtime y Batches se sirven siempre en este nodo, aunque el modelo solo esté en otro.
  - espera: decisión del usuario: relay de WebSocket para realtime y batches federados (decisiones 3 y 4)
  - ref: docs/tasks/federation-modernizacion-plan.md#Hueco 5
  - actualizada: 2026-12-20
