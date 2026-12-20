---
nombre: entrenamiento
objetivo: Entrenamientos gestionados: LoRA, palabras de activación y voz
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 6
---

- [ ] #1 Palabras de activación: entrenar en pod
  - porque: Entrenar palabras de activación en un pod para no ocupar las GPU del hub durante horas.
  - nota: Paquete para pod preparado sin uso (wakeword_manager.py:1954). Faltan volumen de caché, runner, preparación, eventos/artefactos de vuelta y coste/limpieza.
  - ref: docs/tasks/wakeword-training-plan.md#Entrenar en pod: qué falta (07/12)
  - actualizada: 2026-12-20
- [ ] #2 Placas grabadoras para muestras de palabras de activación
  - porque: El firmware de las placas compila pero nunca se ha probado en el hardware real.
  - nota: Parcial: firmware de 5 placas + API wakeword_devices con test. Falta probar en hardware Waveshare S3-AUDIO, Atom Echo e INMP441 (compila, sin probar).
  - ref: docs/tasks/wakeword-training-plan.md#Placas grabadoras (09/12)
  - actualizada: 2026-12-20
- [ ] #3 LoRA de expertos MoE a GGUF y DPO
  - porque: Sin esa conversión no se pueden servir LoRA de modelos MoE como gemma4:26b; DPO va detrás.
  - nota: La conversión de LoRA de expertos MoE a GGUF no existe upstream (probado 03/12 con gemma-4 26B).
  - espera: upstream: conversión de LoRA de expertos MoE a GGUF
  - ref: docs/tasks/training-plan.md#Fuera de alcance por ahora
  - actualizada: 2026-12-20
- [ ] #4 Unsloth Studio: hot-import del adapter, puerto 8000 como backend, watcher de exports
  - estado: borrador
  - porque: Usar en oCabra lo entrenado en Unsloth Studio sin pasos manuales: importar el adapter en caliente y vigilar los exports.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 16 — Unsloth Studio
  - actualizada: 2026-12-20
- [ ] #5 Fine-tuning de voces TTS
  - estado: borrador
  - porque: Crear voces propias (p. ej. la de GLaDOS) ajustando un modelo TTS desde el panel, más allá de clonar con un audio de referencia.
  - ref: docs/archive/PLAN-fases-de-implementacion.md#FASE 7
  - actualizada: 2026-12-20
