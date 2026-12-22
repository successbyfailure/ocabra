---
nombre: ui
objetivo: Interfaz coherente: componentes, idioma y manejo de errores
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 5
---

- [ ] #1 Selects, modales y confirmaciones iguales en todo el panel y usables con teclado
  - complejidad: alta
  - porque: Cada pantalla usa selects, modales y diálogos distintos; los modales sin foco atrapado ni aria-label cuestan con teclado y lector.
  - nota: UI-01 de la revisión. 17/12: 86 <select> nativos (vs 25 StyledSelect), 19 confirm() (vs 18 ConfirmDialog), ~12 modales a mano sin focus trap, 597 <button> vs 148 aria-label.
  - ref: docs/REVISION-2026-11-16.md#Interfaz
  - actualizada: 2026-12-22
- [ ] #2 Interfaz completa en inglés y en castellano
  - complejidad: alta
  - porque: La interfaz mezcla castellano e inglés en el menú y en los mensajes.
  - nota: UI-02 de la revisión.
  - espera: más adelante (20/12: el usuario prefiere soporte en/es antes que elegir un idioma)
  - ref: docs/REVISION-2026-11-16.md#Interfaz
  - actualizada: 2026-12-22
- [ ] #3 Los errores y los estados de carga o vacío se muestran igual en todo el panel
  - complejidad: alta
  - porque: Los errores se muestran de formas distintas o se tragan en silencio (más de 70 catch vacíos).
  - nota: UI-03 de la revisión. 17/12: 302 toast.error, 44 catch con solo comentario y 28 .catch(() => {}); errMsg copiado en 4 sitios; EmptyState en 7 ficheros.
  - ref: docs/REVISION-2026-11-16.md#Interfaz
  - actualizada: 2026-12-22
- [ ] #4 Partir las pantallas más grandes del panel (32 ficheros de más de 500 líneas)
  - complejidad: alta
  - porque: 32 componentes de más de 500 líneas son difíciles de cambiar sin romper algo.
  - nota: REF-18 de la revisión. Parcial (0.132.0: ChatInterface y Federation troceados, rutas lazy). Quedan 32 ficheros >500 líneas (models.ts 1560, Routers 1280, GetModels 1258, Benchmarks 1182, CloudSection 1098, Users 1034).
  - ref: docs/REVISION-2026-11-16.md#Parte 3 — Reestructuración
  - actualizada: 2026-12-22
