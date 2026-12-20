---
nombre: agentes-voz
objetivo: Agentes (MCP, subagentes) y canal de voz Realtime completos
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 12
---

- [ ] #1 Subagentes heredan los ajustes del padre
  - porque: Un subagente usa su propia temperatura, tope de salida y cabeceras aunque la petición del padre pidiera otros.
  - nota: Parcial (0.192, 8022d658): se hereda solo el razonamiento (REASONING_KEYS). Falta temperatura, max_tokens, cabeceras…
  - espera: decisión del usuario: alcance de la fase 3 de agentes
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #2 Handoff entre agentes
  - porque: Que un agente pueda pasar la conversación entera a otro en vez de solo delegarle una subtarea.
  - espera: decisión del usuario: alcance de la fase 3 de agentes
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #3 Resultados de herramienta de más de 256 KB
  - porque: Que una herramienta que devuelve mucho (más de 256 KB) no desborde el contexto del agente.
  - espera: decisión del usuario: alcance de la fase 3 de agentes
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #4 Sesiones MCP persistentes
  - porque: Que un servidor MCP con estado (navegador, shell…) conserve su sesión entre llamadas del agente.
  - espera: decisión del usuario: alcance de la fase 3 de agentes
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #5 Comprobación de grupo del servidor MCP
  - porque: Que a través de un agente solo se usen los servidores MCP de los grupos del usuario.
  - nota: Las cabeceras x-mcp-* por petición ya se reenvían (chat_glue.py:279)
  - espera: decisión del usuario: alcance de la fase 3 de agentes
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #6 Pasos de agente en Realtime sin traza raíz
  - estado: borrador
  - porque: Los pasos de un agente lanzado desde Realtime no cuelgan de ninguna traza raíz y no se ven agrupados al revisar qué hizo.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #7 Realtime: topes de 600 tokens y de razonamiento configurables
  - estado: borrador
  - porque: Sin tope de salida por defecto un agente de voz que razona de más suelta minutos de audio (22 min con gemma4 en «high»).
  - nota: Parcial: razonamiento configurable (realtime_default_reasoning_budget=300 por entorno, por agente y por sesión). Falta tope de salida por defecto (max_response_output_tokens=None) y tope de razonamiento por nivel; el ajuste global no está en la UI.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #8 STT especulativo en Realtime
  - estado: borrador
  - porque: Transcribir durante el silencio previo al commit adelantaría la respuesta de voz.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [x] #9 Música de fondo bajo las frases
  - nota: Hecho en 0.202.0 (5cdfab88): thinking_duck_db + realtime_waiting_mix, con test.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - hecho: 2026-12-17
  - actualizada: 2026-12-17
- [ ] #10 Endpoint de banco de frases
  - estado: borrador
  - porque: Que un dispositivo descargue y guarde sus frases fijas y las reproduzca sin pedir TTS cada vez.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 26 — Agentes modernizados y voz (v0.180–0.189.0, 2026-12-06/09)
  - actualizada: 2026-12-20
- [ ] #11 Subagentes asíncronos: progreso dentro de MCP largas, aviso al padre, persistencia y reparto federado
  - estado: borrador
  - porque: Los subagentes largos solo informan por salto: falta progreso dentro de herramientas MCP largas, aviso al padre sin sondeo y que sobrevivan a un reinicio.
  - ref: docs/tasks/subagentes-asincronos-plan.md#Fases posteriores
  - actualizada: 2026-12-20
