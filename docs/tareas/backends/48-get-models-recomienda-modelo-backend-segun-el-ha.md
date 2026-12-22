# Tarea backends#48: Get models recomienda modelo+backend según el hardware y los instala con un clic

Pedido por el usuario el 21/12.

## Qué cambia

- La ventana «Get models» (también en la primera instalación, `setup.sh`;
  ver v0.160: install.sh/setup.sh + Get models) muestra recomendaciones según
  el hardware: GPU (fabricante y VRAM; NVIDIA, AMD o sin GPU), RAM, CPU y disco.
- Cada recomendación es la pareja modelo + backend (llamacpp_mks CUDA, Vulkan
  o ROCm, rustingstrata…) con la cifra esperada.
- Al hacer clic: descarga el modelo, instala el backend si falta (con el
  flavor de GPU que toque), da de alta el modelo con su configuración
  automática y lo deja listo para cargar, con el progreso de las dos descargas.

## De dónde salen los datos

- Qué cabe: llama-fit / `auto_setup` (configuración automática).
- Cómo rinde: `/docs/models` (`backend/ocabra/docs_content/models.md`).
- Punto de partida medido: Mapache, GTX 1660 6 GB / 32 GB de RAM,
  Qwen3.6-35B-A3B UD-Q4_K_M → RustingStrata 33–34 t/s de generación y 590–610
  de lectura frente a llamacpp_mks 13–17 y 106–132. MoE grandes en GPU
  pequeña → rustingstrata candidato, pendiente de confirmar en AMD
  (backends#46).

## Queda fuera / por decidir

- Cómo se mantiene la tabla de recomendaciones (a mano o desde los benchmarks).
