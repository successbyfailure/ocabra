---
nombre: entrenamiento
objetivo: Entrenamientos gestionados: LoRA, palabras de activación y voz
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 6
---

- [ ] #1 Palabras de activación: entrenar en pod
  - nota: Paquete para pod preparado sin uso (wakeword_manager.py:1954). Faltan volumen de caché, runner, preparación, eventos/artefactos de vuelta y coste/limpieza.
  - ref: docs/tasks/wakeword-training-plan.md#Entrenar en pod: qué falta (07/12)
  - actualizada: 2026-12-17
- [ ] #2 Placas grabadoras para muestras de palabras de activación
  - nota: Parcial: firmware de 5 placas + API wakeword_devices con test. Falta probar en hardware Waveshare S3-AUDIO, Atom Echo e INMP441 (compila, sin probar).
  - ref: docs/tasks/wakeword-training-plan.md#Placas grabadoras (09/12)
  - actualizada: 2026-12-17
- [ ] #3 LoRA de expertos MoE a GGUF y DPO
  - estado: bloqueada
  - nota: Upstream: la conversión de LoRA de expertos MoE a GGUF no existe (probado 03/12 con gemma-4 26B)
  - ref: docs/tasks/training-plan.md#Fuera de alcance por ahora
  - actualizada: 2026-12-06
- [ ] #4 Unsloth Studio: hot-import del adapter, puerto 8000 como backend, watcher de exports
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 16 — Unsloth Studio
  - actualizada: 2026-12-03
- [ ] #5 Fine-tuning de voces TTS
  - estado: borrador
  - ref: docs/archive/PLAN-fases-de-implementacion.md#FASE 7
  - actualizada: 2026-12-17
