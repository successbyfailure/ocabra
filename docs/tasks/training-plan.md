# Entrenamientos (LoRA/QLoRA) gestionados desde oCabra

Estado: en curso. Infraestructura completa y probada (0.172–0.175): datasets
por receta, validación en el hub, entrenamiento local o en pod con checkpoints
y reanudar, batch automático, GGUF y perfil LoRA, Final en pod con el LoRA.
Ningún LoRA de gemma4:12b listo todavía: ver `docs/training/EXPERIMENTS.md`
(registro de experimentos, medidas, costes y lecciones). Sustituye al «job
tracking» pendiente del Bloque 16 del ROADMAP (archivado en `docs/archive/ROADMAP-hasta-2026-12.md`) (Unsloth Studio sigue como
servicio interactivo aparte).

## Objetivo

Preparar datasets, lanzar entrenamientos LoRA/QLoRA en una GPU del hub o en un
pod de RunPod, seguirlos desde la UI y servir el resultado como perfil
`llama_cpp.lora` sobre el modelo instalado, para medirlo con Benchmarks contra
su Final.

## Validado antes de empezar

- E2B (27/11): Unsloth → LoRA GGUF → perfil `llama_cpp.lora` servido por
  oCabra (canario 0/19 → 13/19).
- gemma-4 26B MoE (03/12, pod A40): entrena (0/19 → 18/19, 8,5 min, pico
  18,7 GiB: cabe en la 3090), pero el LoRA de los expertos (PEFT
  `target_parameters`) no convierte a GGUF. Para la 26b: LoRA sin expertos o
  fusionar y cuantizar (decidir al entrenarla).

## Piezas

### Scripts del entrenador (`backend/training/`, corren en la imagen de Unsloth)

No los importa la api: se copian a la carpeta del trabajo y se ejecutan dentro
de `unsloth/unsloth` (local o en el pod).

- `build_mix.py` — construye un dataset a partir de una receta (fuentes de HF,
  split, filtros, cuota por categoría), normaliza a un formato único
  (`{"messages": [...], "tools": [...], "source", "category"}`, mensajes y
  `tool_calls` en formato OpenAI), deduplica, decontamina contra BFCL v4 por
  n-gramas y escribe `train.jsonl`, `eval.jsonl` y `stats.json`.
- `train.py` — QLoRA con Unsloth a partir de `job.json`; emite eventos JSON por
  línea (fase, paso, loss, VRAM), guarda el adaptador, lo convierte a GGUF LoRA
  y escribe `report.json`.
- `pod_runner.py` — en el pod: descarga el paquete del trabajo del hub con un
  token de un solo uso, ejecuta `train.py`, envía los eventos y sube los
  artefactos al hub. El pod no expone puertos.

### Backend (api)

- BD: `training_datasets` (receta, estado, estadísticas, ruta) y
  `training_jobs` (modelo base HF, modelo servido de oCabra al que se aplicará,
  dataset, hiperparámetros, destino `local`/`pod` con su GPU, estado, fase,
  progreso, informe, artefactos, pod, coste, error).
- `core/training_manager.py`:
  - **Local:** reserva la GPU como un servicio (`ensure_vram_free` + lock
    `service:training-<id>`: el scheduler no pone modelos en ella mientras
    dura) y lanza el contenedor con la operación `training.run` de
    docker-agent (como `trtllm.phase`). Lee los eventos del stream.
  - **Pod:** crea el pod (RunPod v2, imagen de Unsloth, sin puertos) y le pasa
    la URL pública del hub y el token. Recibe eventos y artefactos por
    `/ocabra/training/jobs/{id}/pod/*` y termina el pod al acabar o al
    cancelar.
  - Al terminar copia el GGUF LoRA a `models/loras/` y ofrece crear el perfil
    LoRA sobre el modelo servido.
- Datos en `./data/training` (montado en la api como `/data/training`):
  `datasets/<id>/` y `jobs/<id>/`.

### UI (página **Entrenamiento**)

- **Datasets:** recetas (la mezcla de tool calling viene de serie), construir,
  ver estadísticas por fuente y categoría y lo descartado por contaminación.
- **Trabajos:** lanzar (modelo base, modelo servido, dataset, hiperparámetros,
  destino local con GPU o pod con tipo de GPU y coste estimado), lista con
  progreso, detalle con curva de loss, log, informe y artefactos; cancelar;
  «Crear perfil LoRA» y enlace a Benchmarks para medir el perfil.

## Fuera de alcance por ahora

- LoRA de expertos MoE a GGUF (la 26b).
- DPO/preferencias (When2Call `train_pref`): segunda fase.
- Generador de escenarios de orquestación (Fulcrum): siguiente tanda.

## Fuentes de datos

Ver `docs/training/DATASETS.md`.
