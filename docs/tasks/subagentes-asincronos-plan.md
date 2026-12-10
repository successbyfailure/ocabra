# Subagentes asíncronos — plan y entrega inicial

Fecha: 2026-12-10. Versión objetivo: 0.201.0.

## Objetivo

Permitir que un agente principal encargue trabajo a un hijo y continúe su
propio bucle sin esperar. La delegación bloqueante existente sigue siendo la
opción correcta cuando el siguiente paso depende inmediatamente del resultado.

## Contrato entregado

Cada hijo expone `delegate_<slug>` y `spawn_<slug>`. La segunda herramienta
devuelve un `task_id`; las herramientas comunes `check_subagent` y
`cancel_subagent` consultan o cancelan ese trabajo. `list_subagents` permite
reencontrarlo aunque el identificador no quedara en el historial visible. El
resultado terminado se puede recoger desde un turno posterior del mismo
usuario.

El gestor inicial es local al proceso y no escribe contenido en disco ni en la
base de datos. Aplica:

- aislamiento por usuario y aislamiento por ejecución para anónimos;
- timeout y cancelación propagada al ejecutor hijo;
- límite de profundidad y detección de ciclos ya existentes;
- máximo global y por usuario de tareas activas;
- TTL de resultados y recorte antes de entrar en el contexto del padre;
- cancelación ordenada de todo lo pendiente al apagar la API;
- traza independiente para no escribir tarde sobre una petición HTTP cerrada.

## Configuración

- `AGENT_ASYNC_MAX_TASKS` (64): tareas activas máximas en el proceso.
- `AGENT_ASYNC_MAX_TASKS_PER_USER` (8): tareas activas máximas por usuario.
- `AGENT_ASYNC_RESULT_TTL_SECONDS` (900): vida del resultado terminado en el
  buzón en memoria.

Se reutilizan `AGENT_SUBAGENT_TIMEOUT_SECONDS` y
`AGENT_SUBAGENT_RESULT_MAX_BYTES`.

## Fases posteriores

1. Eventos de progreso del hijo, además de los estados discretos.
2. Presupuesto global de hops/tokens/tiempo para todo el árbol.
3. Notificación segura al padre entre hops, sin sondeo explícito.
4. Persistencia opcional y reparto federado. Esto exige decidir semántica de
   reinicio, afinidad de modelos, cifrado/retención y comportamiento en
   `zero_data`; no forma parte del gestor local.

## Pruebas

La entrega cubre compatibilidad con `delegate`, retorno no bloqueante,
recogida posterior, inventario de herramientas, aislamiento entre usuarios,
cancelación y los tests existentes de agentes modernos, streaming, timeout y
recorte de resultados.
