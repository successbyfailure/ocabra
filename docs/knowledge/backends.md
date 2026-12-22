---
nombre: backends
siguiente: 6
---

- #1 [aprendizaje] GPUs AMD sin ROCm: todo sale de sysfs y fdinfo
  - comprobado: 2026-12-20
  - enlaces: backends#30, 136a0ccf
  /sys/class/drm/cardN/device (mem_info_vram_*, gpu_busy_percent, hwmon) es legible dentro de cualquier contenedor sin pasar dispositivos; la VRAM por proceso sale de /proc/<pid>/fdinfo (drm-memory-vram o drm-resident-vram, deduplicar por drm-client-id). El gfx target (gfx1032) está en /sys/class/kfd/kfd/topology/nodes/*/properties emparejando location_id con la dirección PCI.

- #2 [aprendizaje] Vulkan en llama.cpp: --device usa nombres globales
  - comprobado: 2026-12-20
  - enlaces: backends#31, 136a0ccf
  Con CUDA, CUDA_VISIBLE_DEVICES renumera (CUDA0 = primera visible). Con Vulkan se restringe con --device VulkanK y K es el índice global; llama-fit-params --device Vulkan1 imprime "Vulkan1". El primer request tras cargar es lento (compila pipelines): no medir con él.

- #3 [aprendizaje] Build ROCm de llama.cpp portable: rocm/dev-ubuntu-22.04 + rocBLAS/hipBLASLt filtrados
  - comprobado: 2026-12-21
  - enlaces: backends#38, 9f6329db
  Base rocm/dev-ubuntu-22.04:7.2.4-complete (~26 GB en caché de build, glibc 2.35 corre en bookworm). Hay que copiar al bin/ todas las dependencias no-glibc (ldd en 3 pasadas) y bin/rocblas/library + bin/hipblaslt/library filtrados por objetivo (rocBLAS los busca junto a librocblas.so). hipBLASLt no trae gfx1030: en RDNA2 trabaja rocBLAS. Paquete 2,6 GB (1,4 GB comprimido). Sin GPU, --list-devices dice «no ROCm-capable device» y sale 0. gfx1031/1032 (RX 6700/6600) necesitan HSA_OVERRIDE_GFX_VERSION=10.3.0 (amd_gpu.rocm_env). /dev/kfd va en docker-compose.rocm.yml aparte para que un host sin él arranque.

- #4 [aprendizaje] Diagnosticar un nodo federado desde el hub sin el panel
  - comprobado: 2026-12-21
  - enlaces: backends#43, 9a470609
  El túnel del nodo vive en el proceso api del hub: hay que pasar por GET/POST /ocabra/federation/peers/{id}/proxy/<ruta> con auth system_admin. Un JWT firmado desde un python aparte da 401; lo que funciona es una API key temporal (ApiKey con expires_at, generate_api_key) guardada en un fichero 600 dentro del contenedor y revocada al acabar. Ojo: recrear la api borra /tmp del contenedor. Los scripts sueltos necesitan PYTHONPATH=/app. Útil: /ocabra/diagnostics/gpu, /diagnostics/worker-logs/{nombre}, /system/update/check y /system/update/apply (actualiza el nodo en remoto).

- #5 [referencia] Fork llamacpp_mks: dónde vive y qué commit se publica
  - comprobado: 2026-12-22
  - enlaces: backends#11, f8c2159d
  El backend llamacpp_mks se compila del fork github.com/makespacemadrid/llama.cpp-mks, rama ocabra/elastic-kv (el resto de ramas son de upstream). El commit que se empaqueta en OCI lo fija MKS_REF en backend/scripts/publish-native-backends.sh (llama_cpp upstream, LLAMA_REF); se cambia con un commit propio y luego GHCR_TOKEN=$(gh auth token) backend/scripts/publish-native-backends.sh llamacpp_mks [llamacpp_mks-vulkan …]. El commit tiene que estar empujado al fork antes, o el build no lo encuentra. Antes de mover la rama se deja una etiqueta ocabra/elastic-kv-<sha> como vuelta atrás.
