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
- Tarea: `borrador` (se está pensando o moldeando), `pendiente` (lista para
  hacerse), `en_curso`, `a_revisar`, `bloqueada`, `hecha`, `descartada`.
  `a_revisar`, `bloqueada` y `descartada` llevan `nota:`. Un plan no tiene
  estado propio (sale de sus tareas); sólo se descarta.
- Lo que propones tú, como `borrador`; lo que el usuario ha pedido, como
  `pendiente` o `en_curso`. Un borrador lo aprueba el usuario (`aprueba`).
- `hecha` sólo si lo has comprobado (tests y, si toca, desplegado); si
  necesita que el usuario lo pruebe o decida, `a_revisar` con la nota de qué
  probar. Si funciona, `valida` (queda hecha y `validada: fecha`).
- Los números `#n` (tareas y planes) los da el script; no los reutilices.
- El detalle (lo que no cabe en una `nota:` de una línea) va en
  `docs/tareas/<línea>/<n>-<slug>.md`, junto a la tarea: `detalle --crea` lo
  crea, y ahí se va apuntando qué se probó y qué falta. Si el detalle está en
  otro documento, `ref:` apunta a su sección, no al fichero entero:
  `docs/x.md#Título de la sección` (o `docs/informe.md#S-13`: la fila de
  tabla de ese id), `G-112` (su sección de KNOWN_GAPS) o `ADR-0013`.
  `detalle` enseña sólo eso; nunca hace falta leer el ROADMAP entero.
- Lo que el usuario contesta desde el panel de Fulcrum queda en la sección
  `## Del usuario` del detalle, con su fecha. Si la tarea esperaba su
  decisión (`a_revisar` o `bloqueada`), vuelve a `pendiente`: léela antes de
  seguir.

```bash
tareas lista
tareas ver <línea>
tareas añade <línea> "título" [--plan N] [--estado borrador]
tareas plan <línea> "título" [--ref docs/…] [--tarea "…" …]
tareas marca <línea> N --estado en_curso
tareas marca <línea> N --estado a_revisar --nota "qué probar"
tareas hecha <línea> N --commit HEAD
tareas aprueba <línea> N        # borrador (o plan) → pendiente
tareas valida <línea> N         # el usuario lo probó y funciona
tareas convierte <línea> N      # una tarea suelta pasa a ser un plan
tareas detalle <línea> N [--crea]  # la tarea, su detalle y la sección de su ref
tareas comprueba [--arregla]    # también avisa de las ref rotas
```

`actualizada:` (el último día que cambió cada tarea) la pone el script.
Al importar algo de antes, dale su fecha real: `--actualizada AAAA-MM-DD`.
