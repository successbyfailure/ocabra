# Plan backends#1: Strata de punta a punta: descargar, preparar, configurar y servir

Hoy oCabra sólo sirve un modelo Strata preparado a mano (0.212.0 arregló
`model_name`). Mínimo = tareas #2–#5 (usable por API sin entrar al
contenedor); completo = #6–#10. Prioridad baja: llama.cpp (llamacpp_mks) gana o
empata salvo en el prefill caliente.

## Estado del código (22/12)

`backend/scripts/install_strata.sh` instala sólo el paquete de control
(Python 3.12 + `serve/`, con SHA-256 verificado); el motor y los pesos los trae
`strata launch`. No hay operación «Preparar para Strata» ni alta automática ni
en el backend ni en el panel.

## Medidas contra llama.cpp (17/12)

A través de oCabra, con `~/gpu-bench/asimov_big/bench_compare.py` (streaming,
el mismo cliente para los dos):

- Coder IQ1_M en 3060+3090: generación empate (59–66 frente a 56–67); edición
  llama 90 frente a 78 (ngram-mod); 2 peticiones llama 77 frente a 68; prefill
  de 20k llama 789/984, Strata 637 en frío y **2393 la segunda vez**; Strata usa
  3,2 GB menos de la 3060.
- Ornith-35B Q4_K_M sólo en la 3090 (cabe entero): llama 173 t/s y prefill
  4000 frente a Strata 122–142 y 850–1030 (2 slots; con 4×64k, peor).
- Ornith-35B sólo en la 3060 (expertos en RAM, el terreno de Strata): llama
  55–57 (70 con 0.212.0) y prefill 1310 frente a Strata 48–52 y 312–453.
- Strata no soporta gpt-oss ni Gemma 4; Qwen4 sólo en su formato `.strata`
  (Compact/Balanced/Ultra), no el Q4_K_M de ggml-org.

Lo único que se aprovechó de Strata (0.212.0): la VRAM sobrante va a la caché de
expertos, no a contexto que no se usa. Si se investiga su prefill caliente,
mirar su prefill por trozos con la subida de expertos solapada.

## Receta manual (lo que las tareas #2–#4 automatizan)

Dentro del contenedor api:

```bash
docker exec -e STRATA_CONTROL_INSTALL=1 \
  -e XDG_DATA_HOME=/data/backends/xdg-data -e XDG_STATE_HOME=/data/backends/xdg-state \
  -w /data/backends/strata/terminal ocabra-api-1 python/bin/python3.12 setup.py \
  --family F --model M --gguf-dir DIR --data-dir /data/models/huggingface/strata-data \
  --gpu N   # o --gpus 0,1 --layer-split auto
  --context C --parallel P --vision no --setup --no-start --yes
```

- Sin `STRATA_CONTROL_INSTALL` intenta `pip` (el Python del paquete no lo tiene).
- Motor: `strata.py update --no-control --yes`.
- El run config se copia a `strata-data/configs/` (la carpeta `terminal` se
  borra al reinstalar).
- Registrar el modelo con `_runtime.capacity_vram_by_gpu_mb` y crear el perfil a
  mano (no se crea solo: comparte nombre lógico con la versión llama.cpp).
- Los blobs de Ollama necesitan un enlace con nombre `.gguf`.
- En Mapache no se puede preparar en remoto (hace falta exec en el contenedor).
