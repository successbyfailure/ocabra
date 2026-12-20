---
nombre: benchmarks
objetivo: Baterías de benchmarks fiables y calibradas
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 4
---

- [ ] #1 Calibración de las baterías tras 0.156.0
  - porque: Los 18 casos nuevos no se han calibrado con ejecuciones reales: su dificultad y su peso en el ranking pueden estar mal.
  - ref: docs/archive/benchmark-optimizacion-plan.md#Estado tras 0.156.0
  - actualizada: 2026-12-20
- [x] #2 UI para listar y descargar los batches del usuario
  - estado: descartada
  - nota: Obsoleto: Batches ya tiene su vista
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Orden de ejecución
  - actualizada: 2026-12-01
- [ ] #3 Diagnóstico de fallos en Corrala, Fulcrum y Escriba: comprobar si entregaron runs.jsonl + ocabra_replay.py y cablearlo
  - estado: borrador
  - porque: Sin runs.jsonl y ocabra_replay.py de cada proyecto, el diagnóstico «¿modelo o servido?» no puede repetir sus fallos.
  - nota: Parcial: oCabra lo consume desde 0.141.0 (benchmarks/diagnosis/jobs.py); Fulcrum entregado (977a039e). Escriba sin ocabra_replay.py en /docker/escriba (último commit 08/11); Corrala sin copia local para comprobar.
  - ref: docs/tasks/benchmark-diagnosis-encargos.md#Contrato común
  - actualizada: 2026-12-20
