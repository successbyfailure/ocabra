---
nombre: backends
prioridad: P2
estado: activa
creada: 2026-12-17
siguiente: 22
---

- [ ] #11 llama.cpp: la proyección con MTP suma 3,3 GB fijos con 4 slots (real ~450 MB, escala con el contexto) y bloquea MTP en modelos que caben
  - estado: borrador
  - nota: vram_planner.mtp_draft_overhead_mb por slots; Ornith-35B con draft-mtp proyectó 25,8 GB y la admisión lo rechazó (17/12). Además MTP empeora MoE A3B que caben en VRAM (138 vs 173 t/s).
  - actualizada: 2026-12-17
- [ ] #12 llama.cpp: la proyección de micro-lote 2048 + caché de expertos sobreestima ~1 GB y el plan acaba en ub1024 (prefill 1310 → 1000 en la 3060)
  - estado: borrador
  - nota: Probable doble cuenta: búfer de staging de op-offload + caché (con caché no hace falta subir expertos). Medido B: 9,7 GB reales frente a >10,4 proyectados. También: rebalanced_ratios de la admisión sigue proporcional.
  - actualizada: 2026-12-17
- [ ] #13 vLLM 0.29.x: deuda técnica upstream
  - estado: bloqueada
  - nota: Upstream
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🛠️ Deuda técnica upstream — vLLM 0.29.x
  - actualizada: 2026-11-16
- [ ] #14 Investigar e integrar vLLM sleep mode
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🔬 Investigación pendiente — vLLM sleep mode
  - actualizada: 2026-11-16
- [ ] #15 Speculative decoding en Nemotron-H híbrido
  - estado: bloqueada
  - nota: Upstream: no soportado en híbridos
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#🔬 Investigación pendiente — speculative en Nemotron-H híbrido
  - actualizada: 2026-11-16
- [ ] #16 Paralelismo de Qwen 3.8 en Ollama
  - estado: bloqueada
  - nota: Upstream: Ollama no admite más de un slot en qwen35; ya servido por llama.cpp
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Revalidación pendiente — paralelismo de Qwen 3.8 en Ollama
  - actualizada: 2026-11-16
- [ ] #17 Cuarentena de backends sin uso
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Decisiones aplazadas
  - actualizada: 2026-11-16
- [ ] #18 OpenAI Responses API
  - estado: borrador
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Decisiones aplazadas
  - actualizada: 2026-11-16
- [x] #19 Validación manual de TRT-LLM multi-engine
  - estado: descartada
  - nota: TRT-LLM sin uso en producción
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Orden de ejecución
  - actualizada: 2026-11-16
- [x] #20 Tokenizer fingerprint: cableado scanner→BD
  - estado: descartada
  - nota: Hecho: refresh_tokenizer_fingerprints en model_manager y endpoint en api/internal/models.py
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Orden de ejecución
  - actualizada: 2026-11-16
- [x] #21 Pendientes viejos de Bloques 15/17/20/25 (ruff sweep, tests speculative, remap etapa 6, release Bloque 25)
  - estado: descartada
  - nota: Superados por trabajo posterior (ruff limpio, REF-*, OCI)
  - ref: docs/archive/ROADMAP-hasta-2026-12.md#Orden de ejecución
  - actualizada: 2026-11-16

## #1 Strata de punta a punta: descargar, preparar, configurar y servir
- nota: Hoy solo sirve un modelo preparado a mano (0.212.0: model_name arreglado). Mínimo = tareas 1-4 (usable por API sin exec en el contenedor); completo = 5-9. Medido 17/12: llama mks gana o empata salvo prefill caliente del coder (2393 vs 984) — prioridad baja. Detalle y receta manual en memoria project_strata_vs_llamamks_dec17.

- [ ] #2 [mínimo] El instalador del backend instala también el motor (strata update --no-control, cuda12/13 según driver) y los motores de forma de Qwen4 bajo demanda
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #3 [mínimo] Operación «Preparar para Strata» (API + trabajo con progreso): setup.py --setup --no-start con STRATA_CONTROL_INSTALL=1, gguf-dir del modelo ya descargado (enlace .gguf para blobs de Ollama), run config copiado a strata-data/configs/
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #4 [mínimo] Alta automática Strata: registrar strata/<modelo> con config_path, GPU/contexto/slots leídos del run config, _runtime.capacity_vram_by_gpu_mb = VRAM entera de las GPU que usa, y crear el perfil (hoy no se crea por compartir nombre lógico con la versión llama.cpp)
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #5 [mínimo] La admisión respeta las GPU del run config (hoy falla si el planificador elige otras) y test e2e: preparar → cargar → chat/tools/stream → descargar
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #6 [completo] Buscador de descarga con variantes Strata (familias soportadas, formato .strata de Qwen4 Compact/Balanced/Ultra, Inkling, Hy4, Ling) y descarga en su formato
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #7 [completo] Editor del modelo: sección Strata (contexto, slots, visión, MTP/DFlash2, layer split) que re-ejecuta la preparación; aviso de familias no soportadas (gpt-oss, Gemma 4)
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #8 [completo] Preparar en nodos remotos (Mapache, pods) por la federación, sin exec en el contenedor
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #9 [completo] Medir la VRAM real tras cargar y recalibrar la reserva (Strata agarra toda la libre: KV elástico/caché de expertos) para no bloquear el resto de modelos de la tarjeta
  - estado: borrador
  - actualizada: 2026-12-17
- [ ] #10 [completo] Changelog + docs (/docs/models) + quitar pasos manuales de la memoria; volver a medir contra llama mks con la versión de Strata del momento
  - estado: borrador
  - actualizada: 2026-12-17
