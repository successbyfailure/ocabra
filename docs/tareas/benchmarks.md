---
nombre: benchmarks
objetivo: Baterías de benchmarks fiables y calibradas
prioridad: P3
estado: activa
creada: 2026-12-17
siguiente: 4
---

- [ ] #1 Calibrar con ejecuciones reales los 18 casos nuevos de las baterías de benchmarks
  - complejidad: media
  - porque: Los 18 casos nuevos no se han calibrado con ejecuciones reales: su dificultad y su peso en el ranking pueden estar mal.
  - ref: docs/archive/benchmark-optimizacion-plan.md#Estado tras 0.156.0
  - actualizada: 2026-12-22
- [x] #2 UI para listar y descargar los batches del usuario
  - estado: descartada
  - nota: Obsoleto: Batches ya tiene su vista
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Orden de ejecución
  - actualizada: 2026-12-01
- [ ] #3 El diagnóstico «¿modelo o servido?» repite también los fallos de Corrala y Escriba
  - estado: borrador
  - complejidad: media
  - porque: Sin runs.jsonl y ocabra_replay.py de cada proyecto, el diagnóstico «¿modelo o servido?» no puede repetir sus fallos.
  - nota: Parcial: oCabra lo consume desde 0.141.0 (benchmarks/diagnosis/jobs.py); Fulcrum entregado (977a039e, /docker/fulcrum/benchmarks/orchestration/ocabra_replay.py). 22/12: sigue sin haber ocabra_replay.py en /docker/escriba ni copia local de Corrala.
  - ref: docs/tasks/benchmark-diagnosis-encargos.md#Contrato común
  - actualizada: 2026-12-22
