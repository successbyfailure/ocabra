# Tarea backends#46: Saber cuánto de la ventaja de RustingStrata en el PC del tester es del motor y cuánto de configuración

## Lo hecho (hasta 22/12)

- Publicado 0.217.0, 0.217.1 y 0.217.2 (main da578531). Hub y Mapache en 0.217.2
  con el backend instalado.
- 0.217.1: la clave urlsafe podía empezar por «-» (fallaba 1 de cada 64 cargas).
- 0.217.2: logs de RustingStrata en /ocabra/diagnostics/worker-logs.

## Medidas en Mapache

GTX 1660, Qwen3.6-35B-A3B UD-Q4_K_M, 32k q8, mismo GGUF:

| Motor | VRAM | Generación | Lectura |
|---|---|---|---|
| RustingStrata | 4,4 GB | 33–34 t/s (MTP 1: 31, no compensa) | 590–610 |
| llamacpp_mks (auto) | 4,3 GB | 13–17 t/s | 106–132 |

## Lo que falta

La batería del tester (`docs/benchmarks/tester-amd/`, plan 0.217.2) tiene una
fase RustingStrata tras la base y el MTP de Vulkan, probada contra Mapache.
Falta la ventana del tester (backends#47).
