# Segunda tanda en el PC del tester: diseño y qué se decide con cada resultado

RX 6650 XT (8 GB, RDNA2, gfx1032) en una VM con 24 GB de RAM, kernel 6.8, oCabra 0.218.2, `llamacpp_mks` e1cc7c594 (Vulkan con Mesa 25.0.7; ROCm 7.2.4). Casos en [`tanda2.json`](tanda2.json), instrucciones en el [README](README.md#segunda-tanda-23-12-2026-en-adelante-55-y-35). Datos de partida: `resultados-20261222/` (sin commitear en la copia principal del hub).

## backends#55: por qué no carga el preset automático

### Lo comprobado

- **El 22-12, los dos intentos fallidos llevaban `mmap: false` y ninguna carga buena lo llevaba.** Preset `normal`: 49152 de contexto, 4 huecos, KV q8, `n_cpu_moe 41` (todos los expertos en RAM), `moe_cache_mib` 2304/2816, `ubatch 2048`. El worker muere a los 4,3 s de empezar a cargar: `radv/amdgpu: Not enough memory for command submission` → `ErrorDeviceLost`. Las cargas con mmap usaban 539–644 MB de GTT.
- **oCabra elige `mmap: false` solo por la RAM libre.** `core/auto_setup.py` (`moe_in_ram` y `_offload_on`) fija los pesos cuando lo que va a RAM, menos las tablas que se leen bajo demanda, es como mucho el 75 % de la RAM disponible (`PIN_RAM_SHARE`). No mira el backend (CUDA, Vulkan o ROCm) ni el GTT: en `backend/ocabra` no aparece `gtt` en ningún sitio.
- **En el fork, `mmap: false` (`--load-mode none`) cambia dónde se guardan los expertos de la CPU.** Sin mmap van al búfer «host» del dispositivo (`src/llama-model.cpp`, `make_cpu_buft_list`). Con mmap el cargador lo cambia por un búfer de CPU normal (`src/llama-model-loader.cpp:1429`).
- **En Vulkan ese búfer «host» es memoria del dispositivo.** `ggml_vk_host_malloc` (`ggml-vulkan-buffers.cpp:303`) lo reserva con `vkAllocateMemory` en la GPU 0, tipo HostVisible + HostCoherent (+ HostCached).
- **El fork solo fija pesos para CUDA.** Su `fit-params` (`common/common.cpp:1563-1575`) solo propone `load-mode none` con CUDA, y para el resto dice «pinned host experts only help the CUDA backend». oCabra no sigue esa regla.

### Lo inferido (es lo que decide la tanda)

- En amdgpu, la memoria HostVisible del dispositivo es un BO en **GTT**. Con todos los expertos fijados, del orden de 13–16 GB, el envío de trabajo pide que estén residentes a la vez. Si eso pasa del tamaño del GTT, el ioctl de envío falla con ENOMEM, y es justo el mensaje de RADV.
- En kernels recientes el GTT por defecto suele ser la mitad de la RAM (`ttm.pages_limit`), unos 12 GB aquí. El 22-12 no se midió `mem_info_gtt_total`.
- Que el caso con MTP saliera con mmap y cargara se explicaría por el umbral del 75 %, no por el MTP. Su proyección pedía algo más de RAM, y la RAM libre también cambió entre una prueba y otra.
- La caída de RAM libre tras el fallo (de unos 20 a unos 14 GB) podría ser memoria fijada que no se suelta enseguida. Esta tanda mide `Mlocked`, `MemAvailable` y el tiempo de recuperación.

### Los casos (todos con Vulkan salvo el último; `adjust: false`, así que nada más cambia por el camino)

| Caso | Preset | mmap | Para qué |
|---|---|---|---|
| `n55-propuesta-vulkan` | lo que propone hoy el auto-setup, sin aplicarlo | — | ver si hoy volvería a elegir `mmap: false` |
| `n55-mmap-1`, `n55-mmap-2` | el del 22-12 (49152 × 4, caché 2304, ubatch 2048) | sí | control: el **mismo** preset cambiando solo mmap |
| `n55-nommap-1`, `n55-nommap-2` | el mismo | **no** | repetición del fallo, alternada con el control |
| `n55-mtp2-nommap` | el de `llama-auto-mtp2` (40960 × 4, caché 2816, MTP 2) | **no** | separa mmap de contexto y MTP |
| `n55-mtp2-mmap` | el mismo | por defecto | control del mismo día (el 22-12 cargó) |
| `n55-propuesta-rocm`, `n55-rocm-nommap` | el del 22-12 con ROCm | **no** | ¿falla fijar en AMD en general o solo el búfer host de Vulkan (GTT)? |

El orden alterna los dos valores de mmap (sí, no, sí, no) para que una GPU que quede tocada tras un `ErrorDeviceLost` se note en el control siguiente. Los casos de #35 con Vulkan van **antes** que estos, para que un fallo no los contamine. En cada carga se registran:

- antes y después, `mem_info_{vram,vis_vram,gtt}_{total,used}`, `MemAvailable`, `Mlocked`, `Unevictable`, `ttm.pages_limit` y `amdgpu.gttsize`;
- cada 0,25 s mientras carga, VRAM, GTT, RAM libre y Mlocked (`carga_serie`);
- el log del worker y las líneas nuevas del kernel que hablan de GPU o memoria;
- tras un fallo, el estado de la GPU que ve oCabra y cuánto tarda en vaciarse.

### Qué cambio haría según el resultado

1. **`nommap` falla 2/2, `mmap` carga 2/2, el GTT sube hasta cerca de `gtt_total` antes del fallo, `mtp2-nommap` también falla y con ROCm carga.** GTT confirmado. Cambio en `auto_setup.py`: solo `mmap: false` si el motor es CUDA, la misma regla que el fork. En Vulkan no aporta y en AMD tumba la carga. Además, en `amd_gpu.py`, leer `mem_info_gtt_total` y que la admisión rechace con 400 un preset hecho a mano con `mmap: false` en Vulkan cuyos pesos fijados pasen del GTT, en vez de dejar que muera el worker con 503. Tests: plan de un nodo AMD/Vulkan con RAM de sobra que no fija, y preset manual que se rechaza.
2. **Como el 1, pero con ROCm también falla.** Fijar pesos falla en AMD con cualquier motor. Mismo cambio, pero la regla es «no fijar en AMD» (o el tope del GTT/KFD en los dos), y el log de ROCm dirá qué límite toca.
3. **`nommap` falla y el GTT no se acerca al total.** No es el tamaño del GTT. Hay que mirar el log del kernel y el del worker: un tope por reserva (`maxMemoryAllocationSize`) o el heap HostVisible que publica RADV. Mientras tanto, igual que en el 1 (en Vulkan no se fija), y se abre una tarea en el fork para `ggml_vk_host_malloc`.
4. **`mmap` también falla con 49152 × 4 y `mtp2-mmap` carga.** No es mmap: los búferes de cálculo de 49152 × 4 con ubatch 2048 no caben, y la proyección no los cuenta bien en Vulkan. Cambio en el planificador: margen de búferes de cálculo para Vulkan en AMD, o bajar el ubatch del peldaño cuando hay 4 huecos. Test con la proyección medida.
5. **`nommap` carga ahora.** El fallo depende del estado: la RAM libre en ese momento, o lo que dejó una prueba anterior. Se mira la RAM libre mínima y `Mlocked` del caso. El umbral del 75 % de la RAM disponible queda en duda, y se aplica el 1 de todas formas si el GTT medido es menor que lo fijado. #55 sigue abierta con estos datos.
6. **`mmap-2` falla después de `nommap-1` habiendo cargado `mmap-1`.** Un `ErrorDeviceLost` deja la GPU mal. Es una tarea aparte: tras una caída del worker en AMD, oCabra tiene que esperar a que la GPU se recupere (o marcarla) antes de planificar. Es lo que explicaría también el «no cabe» vacío de la 2.ª tanda del 22-12.

## backends#35: Vulkan frente a ROCm

### Mismas condiciones

- Mismo fichero de modelo y mismo preset para los dos motores.
- El pequeño va «tal cual»: el script no toca sus presets.
- En el 35B, ROCm va primero con un preset fijo (32k, 1 hueco, caché 2560). Vulkan arranca del reparto final de ROCm (`same_as`). Si alguno tuvo que encoger la caché para caber, sale en «Error o ajuste» y la pareja no es exactamente igual.
- El nodo ya está en ROCm (así lo dejó la tanda del 22-12), así que solo hay dos cambios de build.
- Las versiones (build, Mesa y ROCm) quedan en cada caso y en la cabecera del resumen.

### Qué haría según el resultado

- **Vulkan gana o empata en escritura con los dos modelos.** Vulkan sigue como build por defecto para RDNA2 en el instalador. Se apunta en `docs/knowledge/backends.md` con las cifras y las versiones de Mesa y ROCm.
- **ROCm gana en lectura y Vulkan en escritura (lo esperable con expertos en RAM).** El defecto se queda como está. La diferencia se documenta en `/docs/models` del nodo, y se valora ofrecer ROCm para cargas de contexto largo.
- **ROCm gana en las dos.** Hay que proponer que el instalador elija ROCm en gfx103x cuando haya `/dev/kfd`, y repetir con otra versión de Mesa antes de cambiarlo, porque depende de ella.
- **El pequeño no carga con uno de los dos.** Es un fallo de esa build en gfx1032 (ROCm necesita `HSA_OVERRIDE_GFX_VERSION=10.3.0`, que oCabra pone). Va a una tarea aparte con el log.
