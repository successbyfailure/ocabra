# Hoja de ruta de oCabra

El trabajo pendiente ya no vive aquí: está en **`docs/tareas/`**, un fichero
por línea de trabajo, con su prioridad, sus tareas sueltas y sus planes. Se
consulta y se edita con `python3 .fulcrum/bin/tareas` (o con las herramientas
`todo_*` desde Fulcrum); el formato está en `docs/tareas/README.md`.

```bash
python3 .fulcrum/bin/tareas lista              # líneas y su progreso
python3 .fulcrum/bin/tareas ver vram-llamacpp  # una línea
python3 .fulcrum/bin/tareas detalle seguridad 1
```

## Líneas de trabajo

| Línea | Prioridad | De qué va |
|-------|-----------|-----------|
| [seguridad](tareas/seguridad.md) | P1 | Lo que queda de la revisión de seguridad del 16/11 |
| [vram-llamacpp](tareas/vram-llamacpp.md) | P1 | VRAM proyectada = real; KV elástica; árbitro de VRAM |
| [backends](tareas/backends.md) | P2 | Strata de punta a punta, proyección de llama.cpp, vLLM, Ollama |
| [federacion](tareas/federacion.md) | P2 | Reparto entre nodos con coste real; túnel |
| [agentes-voz](tareas/agentes-voz.md) | P2 | Agentes, MCP, subagentes y Realtime |
| [entrenamiento](tareas/entrenamiento.md) | P2 | LoRA, palabras de activación, voz |
| [deuda-codigo](tareas/deuda-codigo.md) | P3 | Reestructuración, tests, deuda de la revisión |
| [ui](tareas/ui.md) | P3 | Componentes, idioma, errores |
| [benchmarks](tareas/benchmarks.md) | P3 | Baterías y su calibración |

(Las prioridades vigentes son las de la cabecera de cada fichero; esta tabla
es solo un índice.)

## Dónde está cada cosa

- **Historia hasta diciembre de 2026** (bloques 1–26, decisiones, lo que se
  midió): `docs/archive/ROADMAP-hasta-2026-12.md`.
- **Arquitectura**: `docs/PLAN.md`; las fases de implementación originales,
  en `docs/archive/PLAN-fases-de-implementacion.md`.
- **Planes con trabajo vivo**: `docs/tasks/` (las tareas de `docs/tareas/`
  apuntan a sus secciones con `ref:`). Los ya entregados, en `docs/archive/`.
- **Revisión completa del 16/11** (SEG/BUG/REF/INF/TST/UI):
  `docs/REVISION-2026-11-16.md`; lo que quedaba abierto está en las líneas
  seguridad, deuda-codigo y ui.
