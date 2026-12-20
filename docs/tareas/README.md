# Tareas por líneas de trabajo

Un fichero por línea de trabajo (ADR-0014 de Fulcrum). Se edita con el script
`python3 .fulcrum/bin/tareas` (o con las herramientas `todo_*` dentro de
Fulcrum, que lo dejan en el repo), y así se escribe siempre el mismo formato.
A mano también vale: luego pasa `python3 .fulcrum/bin/tareas comprueba`.

- Una línea es un frente que sigue cuando acaba lo de ahora (seguridad, ui…):
  `activa`, `pausada` o `cerrada` (las cerradas van a `archivo/AAAA/`).
  Prioridad P0–P3.
- Dentro: tareas sueltas (algo pequeño que se hace de una vez) y planes
  (`## #n Título`: algo con fin que necesita varias tareas o tiene un
  documento detrás, en `- ref:`). No hay más niveles: si algo necesita pasos,
  es un plan, y el detalle vive en su documento.
- Dos tipos de entrada (ADR-0016 de Fulcrum):
  - **Pregunta** (`tipo: pregunta`): el usuario contesta, nadie hace nada.
    Con `opciones: A (recomendada) — qué pasa | B — qué pasa` es una decisión
    (exactamente una recomendada; cada etiqueta hasta 120 caracteres y su
    consecuencia hasta 200); sin ellas, un dato.
  - **Tarea**: alguien hace algo. Sin `tipo:`, la haces tú (el agente). Del
    usuario: `tipo: prueba` (`prueba: #4, #5`, lo que valida; se contesta
    funciona o falla; los pasos en `nota:`) y `tipo: accion` (lo que sólo
    puede hacer él: pagar, algo físico, una máquina a la que no llegas; con
    `donde:` o, en `nota:`, qué tiene que hacer).
  Una tarea tuya no es una pregunta («¿…?», «Decidir…»): eso es una pregunta.
  Si puedes hacerlo con lo que tienes, es tuyo aunque lo pida el usuario.
- Título en el idioma del usuario (qué cambia para él, o la pregunta con «?»),
  sin nombres de función, fichero ni códigos: eso va en `ref:`. Y `porque:`,
  una línea: para qué sirve o qué pasa si no se hace. Toda entrada nueva lo
  lleva, también los borradores, los planes y cada tarea de un plan.
- Estados: `borrador` (lo propones, lo aprueba el usuario), `pendiente`,
  `en_curso`, `hecha`, `descartada` (con `nota:`). Una pregunta no está en
  curso. Un plan no tiene estado propio (sale de sus tareas); sólo se descarta.
- `espera:` lo que hace falta antes: una entrada (`#12`, `seguridad#3`), una
  fecha (`2027-01-15`) o un hito en texto, separados por «, ». Si tu tarea
  necesita que el usuario decida o haga algo, crea la pregunta o la acción y
  pon `espera: #n` en la tuya. Cuando se cumple, vuelve sola.
- Lo que propones tú, como `borrador`; lo que el usuario ha pedido, como
  `pendiente` o `en_curso`. Un borrador lo aprueba el usuario (`aprueba`):
  pasa a `pendiente`, lista para encargarse; aprobar no arranca nada.
- `complejidad:` (`baja`, `media` o `alta`), opcional: cuánto cuesta hacerla
  (un arreglo de una línea, unos pocos ficheros, o diseño y muchas piezas).
- `hecha` sólo si lo has comprobado (tests y, si toca, desplegado). Si el
  usuario tiene que probarlo, además una prueba con `prueba: #n` y los pasos:
  si funciona, la tarea queda `validada`; si falla, vuelve a `pendiente`.
- Los números `#n` (tareas y planes) los da el script; no los reutilices.
- El detalle (lo que no cabe en una `nota:` de una línea) va en
  `docs/tareas/<línea>/<n>-<slug>.md`, junto a la tarea: `detalle --crea` lo
  crea, y ahí se va apuntando qué se probó y qué falta. Si el detalle está en
  otro documento, `ref:` apunta a su sección, no al fichero entero:
  `docs/x.md#Título de la sección` (o `docs/informe.md#S-13`: la fila de
  tabla de ese id), `G-112` (su sección de KNOWN_GAPS) o `ADR-0013`.
  `detalle` enseña sólo eso; nunca hace falta leer el ROADMAP entero.
- Lo que el usuario contesta queda en `respuesta:` (resumido) y entero en la
  sección `## Del usuario` del detalle, con su fecha: léelo antes de seguir.
  Las preguntas, pruebas y acciones del usuario no las contestas tú.

```bash
tareas lista
tareas ver <línea>
tareas añade <línea> "título" --porque "para qué" [--plan N] [--estado borrador]
tareas añade <línea> "¿…?" --tipo pregunta --porque "…" --opciones "A (recomendada) — qué pasa | B — qué pasa"
tareas añade <línea> "Probar …" --tipo prueba --porque "…" --prueba "#4" --nota "1. … 2. …" --donde taller
tareas añade <línea> "…" --tipo accion --porque "…" --donde Phobos
tareas plan <línea> "título" --porque "para qué" [--ref docs/…] [--tarea "título | porque" …]
tareas marca <línea> N --estado en_curso
tareas marca <línea> N --complejidad media   # baja | media | alta; "" la quita
tareas marca <línea> N --espera "#12"
tareas hecha <línea> N --commit HEAD
tareas aprueba <línea> N        # borrador (o plan) → pendiente
tareas contesta <línea> N "respuesta"         # pregunta o acción (lo hace el usuario)
tareas contesta <línea> N --funciona | --falla "qué falló"   # una prueba
tareas aplaza <línea> N --espera "2027-01-15"  # o una entrada, o un hito
tareas migra                    # del formato anterior (a_revisar, bloqueada)
tareas convierte <línea> N      # una tarea suelta pasa a ser un plan
tareas detalle <línea> N [--crea]  # la tarea, su detalle y la sección de su ref
tareas comprueba [--arregla]    # avisa de las ref rotas; --arregla quita las esperas cumplidas
```

`actualizada:` (el último día que cambió cada tarea) la pone el script.
Al importar algo de antes, dale su fecha real: `--actualizada AAAA-MM-DD`.
