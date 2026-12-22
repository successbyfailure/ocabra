# Tarea deuda-codigo#15: Tests para las páginas del panel que no tienen

## Qué cambia

Cada una de estas páginas de `frontend/src/pages/` gana un test de página en
`frontend/src/__tests__/` (Vitest + Testing Library, con el cliente de API
simulado como en los tests que ya hay): que se pinta con datos, con lista vacía
y con un error de la API.

ApiKeys, Batches, Federation, Routers, Services, Sessions, Stats, Training,
TrtllmEngines y Users.

Federation y Training ya tienen tests de componentes o de su subcarpeta; aquí
falta el de la página entera.

## Qué queda fuera

- Tests de extremo a extremo (Playwright).
- Cambiar las páginas: si un test destapa un fallo, se apunta como tarea
  aparte. Partir páginas grandes es ui#4.

## Lo decidido

- La lista sale del repaso del 22/12.
