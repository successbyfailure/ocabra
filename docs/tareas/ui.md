---
nombre: ui
objetivo: Interfaz coherente: componentes, idioma y manejo de errores
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 5
---

- [ ] #1 UI-01 · Componentes: StyledSelect, modales con focus trap, ConfirmDialog, aria-label
  - nota: 17/12: 86 <select> nativos (vs 25 StyledSelect), 19 confirm() (vs 18 ConfirmDialog), ~12 modales a mano sin focus trap, 597 <button> vs 148 aria-label.
  - ref: docs/REVISION-2026-11-16.md#Interfaz
  - actualizada: 2026-12-17
- [ ] #2 UI-02 · Un solo idioma en sidebar y mensajes
  - ref: docs/REVISION-2026-11-16.md#Interfaz
  - actualizada: 2026-11-16
- [ ] #3 UI-03 · Política única de errores y de estados de carga/vacío
  - nota: 17/12: 302 toast.error, 44 catch con solo comentario y 28 .catch(() => {}); errMsg copiado en 4 sitios; EmptyState en 7 ficheros.
  - ref: docs/REVISION-2026-11-16.md#Interfaz
  - actualizada: 2026-12-17
- [ ] #4 REF-18 · Trocear los componentes gigantes (22 ficheros >500 líneas)
  - nota: Parcial (0.132.0: ChatInterface y Federation troceados, rutas lazy). Quedan 32 ficheros >500 líneas (models.ts 1560, Routers 1280, GetModels 1258, Benchmarks 1182, CloudSection 1098, Users 1034).
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-17
