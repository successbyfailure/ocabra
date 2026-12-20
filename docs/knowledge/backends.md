---
nombre: backends
siguiente: 3
---

- #1 [aprendizaje] GPUs AMD sin ROCm: todo sale de sysfs y fdinfo
  - comprobado: 2026-12-20
  - enlaces: backends#30, 136a0ccf
  /sys/class/drm/cardN/device (mem_info_vram_*, gpu_busy_percent, hwmon) es legible dentro de cualquier contenedor sin pasar dispositivos; la VRAM por proceso sale de /proc/<pid>/fdinfo (drm-memory-vram o drm-resident-vram, deduplicar por drm-client-id). El gfx target (gfx1032) está en /sys/class/kfd/kfd/topology/nodes/*/properties emparejando location_id con la dirección PCI.

- #2 [aprendizaje] Vulkan en llama.cpp: --device usa nombres globales
  - comprobado: 2026-12-20
  - enlaces: backends#31, 136a0ccf
  Con CUDA, CUDA_VISIBLE_DEVICES renumera (CUDA0 = primera visible). Con Vulkan se restringe con --device VulkanK y K es el índice global; llama-fit-params --device Vulkan1 imprime "Vulkan1". El primer request tras cargar es lento (compila pipelines): no medir con él.
