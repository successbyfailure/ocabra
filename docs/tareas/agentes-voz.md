---
nombre: agentes-voz
objetivo: Agentes (MCP, subagentes) y canal de voz Realtime completos
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 12
---

- [ ] #1 Subagentes heredan los ajustes del padre
  - estado: bloqueada
  - nota: Parcial (0.192, 8022d658): se hereda solo el razonamiento (REASONING_KEYS). Falta temperatura, max_tokens, cabeceras…
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-17
- [ ] #2 Handoff entre agentes
  - estado: bloqueada
  - nota: Fase 3 de agentes, pendiente de decidir alcance
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [ ] #3 Resultados de herramienta de más de 256 KB
  - estado: bloqueada
  - nota: Fase 3 de agentes, pendiente de decidir alcance
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [ ] #4 Sesiones MCP persistentes
  - estado: bloqueada
  - nota: Fase 3 de agentes, pendiente de decidir alcance
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [ ] #5 Comprobación de grupo del servidor MCP
  - estado: bloqueada
  - nota: Fase 3 de agentes, pendiente de decidir alcance. Las cabeceras x-mcp-* por petición ya se reenvían (chat_glue.py:279)
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [ ] #6 Pasos de agente en Realtime sin traza raíz
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [ ] #7 Realtime: topes de 600 tokens y de razonamiento configurables
  - estado: borrador
  - nota: Parcial: razonamiento configurable (realtime_default_reasoning_budget=300 por entorno, por agente y por sesión). Falta tope de salida por defecto (max_response_output_tokens=None) y tope de razonamiento por nivel; el ajuste global no está en la UI.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-17
- [ ] #8 STT especulativo en Realtime
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [x] #9 Música de fondo bajo las frases
  - nota: Hecho en 0.202.0 (5cdfab88): thinking_duck_db + realtime_waiting_mix, con test.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - hecho: 2026-12-17
  - actualizada: 2026-12-17
- [ ] #10 Endpoint de banco de frases
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-09
- [ ] #11 Subagentes asíncronos: progreso dentro de MCP largas, aviso al padre, persistencia y reparto federado
  - estado: borrador
  - ref: docs/tasks/subagentes-asincronos-plan.md#Fases posteriores
  - actualizada: 2026-12-09
