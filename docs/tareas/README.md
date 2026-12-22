# Tareas por líneas de trabajo

Un fichero por línea de trabajo. Esta página es la única referencia de uso
(el porqué, en los ADR-0014, 0016 y 0022 de Fulcrum). Se edita con las
herramientas `todo_*` dentro de Fulcrum o con `python3 .fulcrum/bin/tareas`
(abajo, `tareas`); a mano también vale, y luego `tareas comprueba`.

## Cómo avanza una tarea

| Estado | Qué significa | Quién la hace avanzar |
|---|---|---|
| `borrador` | Una propuesta; nadie ha dicho que sí | El usuario: la aprueba o la descarta |
| `pendiente` | La queremos, falta prepararla | El agente, al completar la ficha |
| `lista` | Se puede encargar sin preguntar nada más | El usuario, al encargarla |
| `en_curso` | Una sesión la lleva (`por:`) | Quien la comprueba |
| `hecha`, `descartada` | Cerrada, con su prueba o su motivo (`nota:`) | |

1. **La ficha decide.** `lista` sólo si están el título, `porque:` (por qué se
   hace), `complejidad:` (baja, media o alta), `comprobar:` (cómo se sabe que
   está hecha) y `zona:` (carpetas o ficheros que toca, con comas); con
   complejidad media o alta, también su detalle: qué cambia, qué queda fuera y
   lo decidido. Lo comprueba el script y dice todo lo que falta.
2. **La cola no se escribe, se calcula** (`tareas cola`): las `lista` que no
   esperan a nada, por prioridad de la línea y orden del fichero. Si su `zona:`
   coincide con la de otra en curso, avisa: no van a la vez salvo que el
   usuario lo diga.
3. **El estado dice cómo está la tarea, no cuándo se lanza.** Aprobar un
   borrador, o un plan, lo deja `pendiente`; no arranca nada.

- **Devolver**: si al hacerla sale una duda o la ficha no vale, vuelve a
  `pendiente` con el motivo (queda en `devuelta:`).
- **A medias**: si la sesión acaba sin cerrarla, sigue `en_curso` con
  `revisar:` (qué pasó) y `por:` (quién la llevó). No vuelve sola a la cola: se
  retoma, se devuelve o se cierra.
- Lo pequeño e inmediato se puede hacer desde `pendiente`, sin la cola.
- `hecha`, sólo si lo has comprobado (tests y, si toca, desplegado).

## Qué hay en un fichero

- Una **línea** es un frente que sigue cuando acaba lo de ahora: `activa`,
  `pausada` o `cerrada` (va a `archivo/AAAA/`), con prioridad P0–P3.
- Dentro, **tareas** sueltas y **planes** (`## #n Título`: algo con fin que
  necesita varias). No hay más niveles. Un plan no tiene estado: sale de sus
  tareas; sólo se descarta.
- Sin `tipo:`, la tarea es del agente. Del usuario, y sólo las contesta él:
  - `tipo: pregunta`: con `opciones: A (recomendada) — qué pasa | B — qué pasa`
    es una decisión (una recomendada; etiqueta hasta 120 caracteres,
    consecuencia hasta 200); sin ellas, un dato.
  - `tipo: prueba`: `prueba: #4, #5` (lo que valida) y los pasos en `nota:`. Si
    funciona, quedan `validada`; si falla, `en_curso` por revisar con lo que pasó.
  - `tipo: accion`: lo que sólo puede hacer él, con `donde:` o qué hacer en `nota:`.
- El título dice qué cambia para el usuario, en su idioma, sin nombres de
  función ni códigos (eso va en `ref:`). Si es una pregunta («¿…?»,
  «Decidir…»), es `tipo: pregunta`. Toda entrada nueva lleva `porque:`.
- Lo que propones tú, `borrador`; lo que pide el usuario, `pendiente` o `en_curso`.
- `espera:` otra entrada (`#12`, `seguridad#3`), una fecha (`2027-01-15`) o un
  hito en texto, separados por «, ». Se cumple sola (el hito lo quita alguien).
  Se puede estar `lista` y esperar, salvo a una pregunta sin contestar: su
  respuesta puede cambiar la ficha.
- El detalle va en `docs/tareas/<línea>/<n>-<slug>.md` (`detalle --crea`). Lo que
  contesta el usuario queda en `respuesta:` y entero en su sección
  `## Del usuario`: léelo antes de seguir.
- `ref:` apunta a la sección de otro documento, no al fichero entero:
  `docs/x.md#Título`, `docs/informe.md#S-13` (fila de tabla), `G-112` o `ADR-0013`.
- Los números `#n` y `actualizada:` los pone el script.

```bash
tareas lista | cola | ver <línea> | detalle <línea> N [--crea] | busca "texto"
tareas añade <línea> "título" --porque "…" [--plan N] [--estado borrador]
tareas añade <línea> "¿…?" --tipo pregunta --porque "…" --opciones "A (recomendada) — qué pasa | B — qué pasa"
tareas añade <línea> "Probar …" --tipo prueba --porque "…" --prueba "#4" --nota "1. … 2. …"
tareas añade <línea> "…" --tipo accion --porque "…" --donde taller
tareas plan <línea> "título" --porque "…" [--ref docs/…] [--tarea "título | porque" …]
tareas aprueba <línea> N        # borrador (o plan) → pendiente
tareas marca <línea> N --complejidad baja --comprobar "…" --zona "src/x, docs/y.md" --estado lista
tareas marca <línea> N --estado en_curso
tareas marca <línea> N --espera "#12"         # "" la quita
tareas marca <línea> N --revisar "qué pasó"   # se queda a medias
tareas devuelve <línea> N "motivo"
tareas hecha <línea> N --commit HEAD
tareas contesta <línea> N "respuesta" | --funciona | --falla "qué falló"   # lo hace el usuario
tareas aplaza <línea> N --espera "2027-01-15"
tareas convierte <línea> N      # una tarea suelta pasa a ser un plan
tareas comprueba [--arregla]    # --arregla quita las esperas cumplidas
tareas migra                    # del formato anterior (a_revisar, bloqueada)
```
