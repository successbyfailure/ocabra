---
nombre: entrenamiento
objetivo: Entrenamientos gestionados: LoRA, palabras de activación y voz
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 8
---

- [ ] #1 Palabras de activación: entrenar en pod
  - complejidad: alta
  - porque: Entrenar palabras de activación en un pod para no ocupar las GPU del hub durante horas.
  - nota: Paquete para pod preparado sin uso (wakeword_manager.py:1954). Faltan volumen de caché, runner, preparación, eventos/artefactos de vuelta y coste/limpieza.
  - ref: docs/tasks/wakeword-training-plan.md#Entrenar en pod: qué falta (07/12)
  - actualizada: 2026-12-22
- [ ] #2 Probar el firmware de las placas grabadoras de muestras que sólo compila
  - complejidad: media
  - porque: El firmware de las placas compila pero nunca se ha probado en el hardware real.
  - nota: Parcial: firmware de 5 placas + API wakeword_devices con test. Falta probar en hardware Waveshare S3-AUDIO, Atom Echo e INMP441 (compila, sin probar).
  - espera: #6
  - ref: docs/tasks/wakeword-training-plan.md#Placas grabadoras (09/12)
  - actualizada: 2026-12-22
- [ ] #3 Servir LoRA de modelos MoE (gemma4:26b) convirtiendo sus expertos a GGUF
  - complejidad: alta
  - porque: Sin esa conversión no se pueden servir LoRA de modelos MoE como gemma4:26b.
  - nota: La conversión de LoRA de expertos MoE a GGUF no existe upstream (probado 03/12 con gemma-4 26B).
  - espera: upstream: conversión de LoRA de expertos MoE a GGUF
  - ref: docs/tasks/training-plan.md#Fuera de alcance por ahora
  - actualizada: 2026-12-22
- [ ] #4 Usar en oCabra lo entrenado en Unsloth Studio sin pasos manuales
  - estado: borrador
  - complejidad: media
  - porque: Usar en oCabra lo entrenado en Unsloth Studio sin pasos manuales: importar el adapter en caliente y vigilar los exports.
  - nota: Bloque 16: importar el adapter en caliente, usar su puerto 8000 como backend y vigilar la carpeta de exports.
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🚧 Bloque 16 — Unsloth Studio
  - actualizada: 2026-12-22
- [ ] #5 Ajustar voces TTS propias desde el panel
  - estado: borrador
  - complejidad: alta
  - porque: Crear voces propias (p. ej. la de GLaDOS) ajustando un modelo TTS desde el panel, más allá de clonar con un audio de referencia.
  - ref: docs/archive/PLAN-fases-de-implementacion.md#FASE 7
  - actualizada: 2026-12-22
- [ ] #6 Conectar las placas grabadoras sin probar (Waveshare S3-AUDIO, Atom Echo, ESP32 + INMP441) al equipo de Fulcrum
  - tipo: accion
  - porque: Su firmware compila pero sólo se puede probar con la placa conectada; aquí no hay ninguna.
  - nota: Basta con las que tengas; la ESP32-S3-BOX-3 ya está probada.
  - donde: Dispositivos de Fulcrum (USB del hub o del taller)
  - actualizada: 2026-12-22
- [ ] #7 Entrenamiento por preferencias (DPO) con los pares de When2Call
  - estado: borrador
  - complejidad: alta
  - porque: Segunda fase del entrenamiento gestionado: enseñar al modelo a preferir una respuesta frente a otra, no sólo a imitar ejemplos.
  - nota: Separada de entrenamiento#3 (antes iban juntas): DPO no depende de la conversión MoE.
  - ref: docs/tasks/training-plan.md#Fuera de alcance por ahora
  - actualizada: 2026-12-22
