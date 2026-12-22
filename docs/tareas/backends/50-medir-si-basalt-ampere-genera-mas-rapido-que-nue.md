# Tarea backends#50: Medir si Basalt-Ampere genera más rápido que nuestro llama.cpp con Qwen4-35B en la 3090

## Primer intento (22/12)

- Fork compilado (imagen basalt-ampere:test, sólo sm_86/qwen4exp); nuestro
  Q4_K_M de producción se convierte tal cual a .basalt (35 GB, 4 min) + DFlash2.
- Parado: la caché de expertos y la tabla n-gram bloquearon ~21 GB de RAM y el
  host se ahogó ~3 min (carga 241, healthcheck de Ollama caducado; recuperado).
- Único dato: ~145 t/s sin borrador, 21 GB de VRAM, 64k int8, con el host
  saturado.

## Lo que falta

- La medida de llama.cpp en las mismas condiciones.
- run.sh ya corregido (tope de 12 GB de RAM, --ple-io direct, parada por
  RAM/carga/tráfico), sin relanzar: espera a backends#52.
- Todo en ~/gpu-bench/basalt; la entrada temporal
  llamacpp_mks/prueba-qwen4-3090 está por borrar.
