# Benchmarks por aplicación

oCabra puede ejecutar bajo demanda los datasets que mantienen las aplicaciones
que lo consumen. No forman parte de CI, no bloquean despliegues y no aplican
umbrales automáticos: una persona decide qué suites ejecutar y cómo interpretar
la comparación.

Los datos y la lógica de evaluación permanecen en el repositorio de cada
aplicación. oCabra solo contiene el contrato de ejecución, ejecuta el runner
declarado y conserva su resultado sin recalcular la puntuación oficial. La UI
puede derivar una valoración multicriterio para comparar modelos, pero no la
escribe sobre el resultado original.

## Ejecución desde la UI

La página **Benchmarks** (rol `model_manager`) abre en **Resultados** y separa
tres espacios: comparativa gráfica, ejecuciones/histórico y lanzamiento de
pruebas. Agrupa los perfiles por modelo y permite seleccionar sus backends como
burbujas independientes, filtrar el historial, reintentar desde el modelo
fallido y repetir una configuración. Antes de encolar muestra una duración
estimada, su rango y confianza, con desglose por modelo: prioriza muestras
limpias del mismo perfil y configuración, usa la mediana de la suite si no las
hay y escala por número de casos los perfiles de Corrala e IFEval. Una cadena
reanudada suma sus tramos útiles, pero descarta todo lo anterior a una
contaminación tardía; los modelos ya aceptados de una ejecución activa se
incorporan sin esperar a que termine la cola completa. La primera
preparación del dataset y las pausas por tráfico se señalan como tiempo no
incluido. Los resultados conocidos de Escriba,
Corrala, BFCL e IFEval se normalizan para ofrecer rankings por métrica y prueba,
líderes y tabla comparativa; Corrala añade un agregado de calidad ponderado por
casos. El JSON bruto siempre se conserva y puede descargarse junto con el
entorno de cada intento. Un esquema nuevo muestra como alternativa sus métricas
escalares, sin ocultar los datos.

### Ranking global

La portada de Resultados clasifica la combinación exacta `perfil + backend`,
no un nombre de modelo ambiguo. El perfil predeterminado **Equilibrado** asigna
15 puntos a cada una de las seis dimensiones de calidad (Corrala, Escriba,
BFCL, IFEval, Fulcrum y Mapa) y 10 a velocidad. También hay perfiles para
agentes, texto y velocidad, además de pesos personalizados.

La calidad conserva la escala absoluta que devuelve cada scorer. Para Escriba
se usa la media armónica de cobertura y precisión; Corrala usa su agregado por
casos; BFCL e IFEval usan respectivamente `non_live_accuracy` (o la métrica de
la suite disponible) y `strict_prompt_accuracy`. Mapa usa `overall_accuracy`
y conserva el desglose por habilidad. La velocidad se normaliza frente al
modelo más rápido de la cohorte; la fiabilidad se muestra como diagnóstico.

Una batería ausente aporta cero en vez de redistribuir su peso. El modelo debe
tener al menos tres de las seis dimensiones de calidad para entrar en la
clasificación; los resultados parciales siguen visibles, pero sin puesto. La UI
muestra cobertura, contribución de cada factor, fuentes y frontera de Pareto
calidad-rendimiento. Los filtros de versión de oCabra y hardware permiten
restringir el cálculo a una cohorte homogénea. Para BFCL se prefiere `core`
sobre `simple_python` y para IFEval `full` sobre `quick`; dentro de la misma
suite se toma el resultado limpio más reciente de cada perfil/backend.

La unidad de trabajo es `aplicación + suite + modelo`: los modelos se ejecutan
secuencialmente para que una contaminación afecte solo al modelo en curso. La
barra de progreso cuenta únicamente modelos aceptados; el historial de
intentos explica cuáles se descartaron y si coincidieron con tráfico externo.
Una segunda barra muestra los casos completados dentro del modelo actual en los
runners que publican avance estructurado; durante preparación o en runners
externos sin ese contrato se mantiene indeterminada. El tiempo restante de la
prueba combina ese avance observado con el histórico del mismo perfil, y el
tiempo total añade los modelos aún pendientes. Solo suma tramos efectivos de
ejecución: el tiempo pausado y todo lo anterior al último intento contaminado
quedan fuera.

El ejecutor crea una identidad y una API key internas efímeras. Mientras corre
observa las peticiones en vuelo de `ModelManager`; cualquier petición de otra
identidad se considera tráfico real. El tráfico de usuarios tiene prioridad,
pero no se desperdicia la medida:

- **Pruebas de rendimiento** (`rapida`, `criba` de oCabra, `velocidad`,
  `velocidad_embeddings`): cualquier petición ajena contamina la medida y se
  repite entera.
- **Pruebas de calidad** (el resto): solo interrumpe el tráfico que **compite**
  por el modelo medido: el que va al mismo modelo, el de un modelo que comparte
  su GPU o el de uno sin cargar (cargarlo puede desalojar al medido). Un modelo
  ya cargado en otra GPU o en CPU no la interrumpe. Al terminar, un intento de
  calidad que coincidió con tráfico **no se repite**: la nota vale y queda
  anotado en `environment.externalTraffic` con `speedReliable: false` (el
  ranking no usa su velocidad).

Cuando hay que pausar, con la pausa automática activa:

1. termina el subprocess del runner (no congela una inferencia a medias);
2. marca el intento como interrumpido o contaminado;
3. conserva checkout, resultados parciales y log en `/data/benchmarks`;
4. espera `BENCHMARK_QUIET_PERIOD_S` sin tráfico;
5. vuelve a invocar el runner con `--skip-done` o, si ya había terminado
   contaminado, desde un checkout nuevo.

`request_stats` se consulta al terminar como segunda red: detecta peticiones
cortas que hayan empezado y acabado entre dos sondeos. En las pruebas de rendimiento, solo un
intento sin solapes entra en los resultados limpios. Una pausa manual usa el mismo
checkpoint, pero nunca se reanuda sola.

Cada intento anota el commit exacto del dataset, las versiones de oCabra,
Python, scorer y módulos de backend disponibles (commit de fuentes en los
nativos, versión de paquete u OCI digest), el perfil/preset/contexto
efectivos, el nodo y todas las tarjetas que sirvieron las llamadas (modelo y
VRAM). También conserva número de peticiones, errores y tokens. Si un runner
falla, **Reintentar modelo** reutiliza su workspace y checkpoint; **Repetir
todo** crea una ejecución nueva. Un intento contaminado nunca entra en el
resultado aceptado: con pausa automática espera tráfico cero y sin ella se
reencola inmediatamente.

### Planes, horarios e histórico

El mismo formulario puede guardarse como plan reutilizable. Un plan fija la
suite, revisión, argumentos y selección exacta de perfiles/backends, y puede
programarse uno o varios días de la semana a una hora en una zona horaria IANA.
La tarjeta del plan muestra próxima y última ejecución, permite lanzarlo ahora,
editarlo, activarlo o eliminarlo. Dos disparos del mismo plan nunca se solapan:
si su ejecución anterior sigue en cola, pausada o corriendo, el vencimiento se
avanza sin duplicarla.

Las ejecuciones terminadas de una suite pueden compararse de cuatro en cuatro.
Una de ellas puede marcarse como referencia única; la tabla histórica muestra
el valor y su delta por modelo y prueba, junto con la versión de oCabra, backend
y GPU registrados. La referencia se devuelve aunque sea más antigua que el
límite normal del historial.

### Medir en un nodo de la federación

El formulario y los planes tienen un selector **Nodo** cuando hay peers. Con
un nodo elegido, el runner sigue ejecutándose en este hub (datasets, Git,
credenciales y la base de Corrala no salen de aquí) y su URL base pasa a ser
`<BENCHMARK_BASE_URL>/_node/<nodo>`: cada petición se fuerza a ese nodo como
con `X-Ocabra-Node`. Los modelos que se ofrecen son los que el nodo anuncia en
la federación (los nodos anteriores a 0.97 solo anuncian los que tienen
cargados).

Lo que cambia respecto a una medida local:

- **Contaminación.** El tráfico del hub no cuenta, porque no comparte
  hardware. Cuenta el que llega a ese nodo: el que este hub le mandó por otros
  usuarios y el que atendió por su cuenta, leído de su `/ocabra/stats/recent`
  al terminar cada intento. Sin acceso completo al nodo esa lectura no es
  posible y el entorno lo marca como `nodeTrafficVerified: false` (sin
  comprobar, no limpio). No hay pausa durante la ejecución por tráfico del
  nodo; el intento afectado se descarta y se repite al terminar.
- **Verificación del nodo.** Si alguna petición del modelo medido se sirvió en
  otro sitio (el nodo no lo tenía y respondió el hub, por ejemplo), o no hay
  ninguna, el intento falla con el motivo en lugar de dar un resultado de otro
  hardware. Los modelos auxiliares que fija la suite (el reranker de la suite
  `embeddings` de Escriba, jueces…) se sirven donde estén: no son lo que se
  mide, y el entorno anota dónde fueron (`auxiliaryNodes`).
- **Entorno.** Guarda el nombre del nodo, su versión de oCabra y sus GPU (con
  los índices del nodo, no los del hub).
- **Tiempos.** El túnel añade latencia a TTFT y a la duración total, no a los
  tokens/s ni a los fps que mide el motor.
- **Resultados.** El ranking trata el mismo perfil en otro nodo como otra fila
  (`backend @ nodo`) y la huella del histórico añade `en <nodo>`.

Corrala requiere `uv` (incluido en la imagen API) y una PostgreSQL desechable.
Por defecto oCabra crea `<base principal>_bench`; se puede indicar otra con
`BENCHMARK_CORRALA_DATABASE_URL`, cuyo nombre debe contener
`bench`/`test`/`scratch`/`tmp`. Para repositorios privados se configura un token
de solo lectura en `BENCHMARK_GIT_TOKEN`; se pasa a Git por entorno y no se
escribe en comandos ni logs.

## Suites disponibles

```bash
python3 -m benchmark.app_benchmarks list
```

**Escriba** expone cuatro suites:

- `llm`: extracción de claims y velocidad sobre transcripciones de reuniones.
- `stt`: WER y velocidad de transcripción sobre VoxPopuli en español.
- `stt_diarization`: DER, JER, hablantes detectados y velocidad sobre cuatro
  reuniones AMI SDM multihablante con anotación temporal gold.
- `embeddings`: recuperación, clustering y reranking sobre evidencia de reuniones.

**Corrala** expone `llm`: 83 casos de triage Zammad, routing de GLaDOS,
subagentes y bucles, con perfiles `quick` (34), `standard` (54), `full` (83)
y `final` (83 × 3 pasadas).

**BFCL v4** usa el scorer oficial de Berkeley y la interfaz OpenAI de tools:

- `simple_python`: llamadas simples a funciones Python.
- `core`: todo el bloque no-live (simple Python/Java/JavaScript, múltiple,
  paralela, paralela múltiple e irrelevancia).

**IFEval** usa los prompts y el scorer oficial de Google:

- `quick`: los primeros 50 prompts, útil para iterar.
- `full`: los 541 prompts oficiales.

Las revisiones de BFCL e IFEval están fijadas a un commit, no a una rama
móvil. Sus adaptadores viven en oCabra, guardan una respuesta tras cada caso y
aceptan `--skip-done`; por tanto una pausa continúa por el primer caso pendiente.
También escriben atómicamente el avance por casos en la ruta indicada por
`OCABRA_BENCHMARK_PROGRESS_PATH`, incluida la fase de scoring.
La primera ejecución crea entornos aislados con `uv` dentro del cache de
benchmarks. BFCL instala el proyecto oficial completo y ese primer arranque es
sensiblemente más lento; no modifica el entorno Python de la API.
IFEval descarga una sola vez `punkt_tab`, requerido por el tokenizer NLTK de
su scorer oficial, en la misma caché persistente.

## Ejecutar Escriba

La URL nunca tiene un valor por defecto para evitar medir accidentalmente el
servidor de producción. La clave se lee del entorno: el orquestador no la añade
al comando ni a los metadatos. Como `runner.log` conserva la salida de un script
externo, solo deben ejecutarse revisiones de confianza que no impriman secretos.

```bash
export OPENAI_COMPATIBLE_URL=https://ocabra.example.org
export OPENAI_COMPATIBLE_KEY=...

# Clona Escriba y fija exactamente esta revisión.
python3 -m benchmark.app_benchmarks run escriba llm \
  --revision c2fa051095f11339111dcd9d1aacef337f3e0ee2 \
  --models gemma4:12b,gemma4:26b

# Usa un checkout local; queda anotado si contiene cambios sin commit.
python3 -m benchmark.app_benchmarks run escriba embeddings \
  --source /ruta/a/escriba \
  --models qwen3-embedding:0.6b,qwen3-embedding:4b
```

STT necesita descargar los WAV la primera vez. `--prepare` ejecuta el script
de preparación declarado por Escriba antes del benchmark:

```bash
python3 -m benchmark.app_benchmarks run escriba stt \
  --source /ruta/a/escriba \
  --prepare \
  --models whisper-large-v3-turbo
```

La suite de diarización descarga una selección fija de AMI SDM cuya revisión
y reuniones mantiene Escriba. Un smoke de una reunión se lanza así:

```bash
python3 -m benchmark.app_benchmarks run escriba stt_diarization \
  --source /ruta/a/escriba \
  --prepare \
  --models whisper-large-v3-diarized \
  --suite-arg=--limit \
  --suite-arg=1
```

Para pasar opciones propias del runner se repite `--suite-arg`. Si el valor
empieza por `--`, se usa la forma con signo igual para que `argparse` no lo
confunda con una opción del orquestador:

```bash
python3 -m benchmark.app_benchmarks run escriba llm \
  --source /ruta/a/escriba \
  --models qwen3.8:27b \
  --suite-arg=--reasoning \
  --suite-arg=--skip-done
```

Antes de una ejecución larga se puede inspeccionar la revisión y el comando:

```bash
python3 -m benchmark.app_benchmarks run escriba llm \
  --source /ruta/a/escriba \
  --base-url http://localhost:8000 \
  --dry-run
```

## Resultado archivado

Cada ejecución crea un directorio ignorado por Git:

```text
benchmark/results/<aplicación>/<suite>/<fecha>_<aplicación>_<suite>_<revisión>/
├── run.json       # contexto reproducible, sin credenciales
├── results.json   # salida bruta producida por la aplicación
├── runner.log
└── prepare.log    # solo cuando se usó --prepare
```

`run.json` conserva:

- revisión y estado limpio/sucio del repositorio de la aplicación;
- hash del contenido versionable del dataset;
- versión que devuelve `GET /version` y URL medida;
- modelos, argumentos, tiempos, Python y plataforma;
- revisión local de oCabra desde la que se lanzó el runner.

Los audios descargados no entran en el hash para no leer cientos de megabytes
en cada ejecución. Si se descargan de forma determinista, su manifiesto, rutas
de origen y script de descarga sí quedan incluidos.

## Añadir otra aplicación

Se crea un JSON en `benchmark/apps/<aplicación>.json` con:

- repositorio y revisión predeterminada;
- raíz del dataset dentro de ese repositorio;
- por cada suite: script, patrón del resultado y opción de modelos;
- opcionalmente, un script de preparación de assets.

Los benchmarks públicos cuyo repositorio no ofrece una CLI compatible pueden
declarar `local_runner` en lugar de `script`. El adaptador se incluye en
`backend/ocabra/benchmarks/runners/`, recibe `--source-root` y debe escribir el
resultado dentro del checkout conforme a `result_glob`. Solo se usa para
adaptar transporte y salida: el dataset y el cálculo de la puntuación siguen
siendo los de la revisión oficial fijada.

Las rutas deben ser relativas y no pueden salir del repositorio. El runner usa
`python -I`, pero eso **no es un sandbox**: tanto el manifiesto como la revisión
de la aplicación deben ser de confianza antes de ejecutarlos.

## Alcance de las métricas

El orquestador no recalcula ni corrige puntuaciones. Las definiciones de gold,
normalización, muestreo y métricas pertenecen a cada aplicación y deben
versionarse junto al dataset. Esto permite que Escriba evolucione su evaluación
sin acoplarla al ciclo de releases de oCabra, y que una comparación histórica
pueda volver siempre a la revisión exacta que produjo el resultado.

## Velocidad, criba y capacidades

En **Benchmarks → Lanzar → Batería**, elige **Criba · corta** para comparar
rápidamente los modelos o **Final · larga** para medirlos con las suites
completas. Cada botón prepara una batería editable que se encola por separado.
Puedes lanzar la final directamente con todos los modelos que selecciones.
La criba mide 12 casos de BFCL y 12 de IFEval, el perfil quick de
Corrala, una transcripción S de Escriba, una repetición de Fulcrum y tres
extracciones de documentos. Añade seis casos de fidelidad a fuentes y seis del
mapa complementario. La final usa BFCL core, IFEval full, nueve extracciones,
doce casos de fuentes y dieciocho del mapa complementario.

La batería de velocidad mide tres tamaños en serie y una carga mixta a cuatro niveles de concurrencia. El resultado conserva el número real
de tokens y los tiempos por tamaño. Si el motor no comunica tiempos propios,
el prefill efectivo divide los tokens de entrada entre el tiempo hasta el
primer token (incluye cola y red). La generación usa los intervalos entre
tokens recibidos. La suite rápida hace una sola petición. La vista de
capacidades muestra porcentajes por modelo y motor. Un guion indica que
falta una medida. La recuperación exige copiar la clave exacta en documentos
de 128, 512 y 1024 registros a profundidades del 10 %, 50 % y 90 %.
El mapa complementario publica tasas separadas para salida estructurada,
razonamiento cuantitativo, contexto real, estado conversacional, seguridad
agéntica y robustez en español. Los casos son deterministas, exigen JSON exacto
y están versionados como `capacidades-v1`.

### Cómo se puntúan fuentes, capacidades y documentos

Desde la 0.166.0 (`scoring_revision: contenido-v2`) el **contenido** se puntúa
aparte del **formato**:

- Se acepta el JSON aunque venga en un bloque de código Markdown o rodeado de
  texto; textos sin distinguir mayúsculas, espacios ni punto final; números con
  tolerancia de un céntimo; en fuentes, un número donde se pedía texto; en
  documentos, la clave dentro de una frase. Algunos casos admiten respuestas
  alternativas igual de correctas (`accept`, p. ej. «ISO 8601» por «ISO»).
- `strict_format_rate` mide aparte el JSON exacto, sin envoltorio, con los tipos
  pedidos. `invalid_format_rate` es «no hay JSON utilizable».
- `truncated_rate`: respuestas cortadas por el tope de salida (4096 tokens,
  razonamiento incluido). No miden capacidad: con un tope de 256 los modelos que
  razonan lo agotaban y devolvían la respuesta vacía.
- La final repite cada caso tres veces con el muestreo del despliegue (la criba,
  una): `always_passed_rate` y `unstable_case_rate` separan «no sabe» de «a veces
  falla». Fuentes publica además `over_abstention_rate` (contesta `null` cuando
  sí había respuesta).

Las respuestas de cada caso se guardan en el `runs.jsonl` de los artefactos del
intento, así que un cambio de criterio no obliga a repetir ejecuciones:

```bash
python -m ocabra.benchmarks.regrade            # qué cambiaría
python -m ocabra.benchmarks.regrade --apply    # aplicarlo (la nota anterior queda en metrics_before)
```

### Versión del benchmark

Dos notas de la misma prueba solo se comparan si se midieron con la misma
versión de casos y puntuación. Cada intento la publica como
`benchmarkVersion`, que sale del `results.json` de la suite por este orden:

1. `benchmark_version` en la raíz: **el campo común**. Una suite nueva, o una
   que no tenga ya su propio campo, debe publicarlo y subirlo con cualquier
   cambio que pueda alterar la nota (casos, etiquetas, prompts, puntuación);
   no por cambios que no la toquen. Es distinto de `schema_version`, que es la
   versión del formato del fichero.
2. `dataset.version`: Corrala (su `data/VERSION.json`; 1.x se arregla
   repuntuando, 2.0 obliga a repetir).
3. `dataset_revision`: las suites deterministas de oCabra (`fuentes-v2`…).

El ranking toma como vigente la versión de la medida válida más reciente de
cada benchmark (por app; por suite en las de oCabra) y deja fuera las notas de
versiones anteriores: la celda muestra «v. anterior» con la versión medida y la
vigente. Las suites que no publican versión siguen comparándose como antes.

### Notas que no valen

Un intento terminado puede tener una nota que no mide el modelo. El API lo
indica en el `scoringIssue` del intento, la tabla de intentos lo enseña como
«nota no válida» con el motivo, y el ranking lo salta y usa la medida válida
anterior. Nada se borra: las capturas de esos intentos se conservan.

- Se detectan solos: Escriba sin nota de calidad (sin `precision`, con error o
  sin llegar a medir) y más del 5 % de casos perdidos por timeout
  (`timeout_rate`: el proveedor no contestó ni tras reintentar; esos casos se
  cuentan como fallados en vez de tumbar la suite).
- Los marca `python -m ocabra.benchmarks.invalidate --apply`, comprobando cada
  caso con sus capturas y artefactos (sin `--apply` solo informa): errores
  429/5xx de un proveedor externo en más del 2 % de las peticiones; respuestas
  cortadas por topes que ya no se usan (256 tokens en las suites deterministas
  antes de la 0.166.0; 4096 en IFEval antes de la 0.167.0, si son más del 5 % y
  al menos dos); `ollama/gemma4` en IFEval con el tope de 4096; y pods medidos
  antes de la 0.145.6, que no recibían el muestreo de nuestros perfiles. La
  marca queda en `result.invalid` con la regla, el motivo y la fecha.

La suite **Velocidad de embeddings** (`ocabra/velocidad_embeddings`) es
independiente de la evaluación de calidad de Escriba. Calienta el modelo,
mide tres repeticiones con lotes nativos de 1, 8 y 32 textos y después cuatro
peticiones de ocho textos con concurrencia 1, 2, 3 y 4. Publica vectores/s,
tokens/s, latencia p50, dimensión y tiempo total del lote. Para comparar CPU y
GPU deben usarse perfiles del mismo modelo y cuantización; un perfil CPU fija
`load_overrides.gpu_layers: 0`.

BFCL e IFEval admiten un máximo configurable de 1 a 32 casos simultáneos
(4 por defecto en el hub), acotado por los slots del modelo en el destino.
Con capacidad desconocida usan un solo caso. El runner conserva el orden
original para puntuación, diagnóstico y exportación.

### Velocidad por hardware y backend

En **Benchmarks → Velocidad**, filtra independientemente por hardware y
backend, o acota por host, modelo y prueba. La vista parte del último
intento válido por combinación. Activa **Ver todos los intentos** para
consultar resultados anteriores y abre un modelo para ver el contexto,
el preset y las versiones registradas en esa medición.

Las columnas ×1 a ×4 muestran la métrica de lote elegida. Las tasas
históricas de Corrala y Escriba proceden de sus propios escenarios y solo
aparecen en Generación. El hardware procede del intento guardado y la
interfaz indica cuando el nodo remoto no confirmó sus GPUs.
La pestaña **Embeddings** usa el mismo histórico con protocolo homogéneo y
reconoce como CPU los perfiles cuyo snapshot fija `gpu_layers` a cero.

### Qué se guarda de cada medida

Cada intento guarda en `environment.model.snapshot` una foto de cómo se midió,
pedida al terminar a la máquina que sirvió el modelo (hub, nodo o pod):

- **Configuración pedida:** contexto, slots, tipo de KV, `gpu_layers`,
  `split_mode`/`tensor_split`, batch, MTP, visión, plantilla de chat, presets y
  muestreo por defecto del perfil.
- **Pesos** (`weights`, de `GET /ocabra/models/{id}/weights`): cuantización
  leída de la cabecera GGUF (`general.file_type`; el nombre del fichero no sirve,
  un blob de Ollama se llama como su sha256), arquitectura, tamaño y los del
  borrador MTP y el proyector de visión. Solo backends de la familia llama.cpp.
- **Reparto real** (`placement`, de `/ocabra/models/activity`): VRAM medida por
  NVML en cada GPU, RAM del host del worker (expertos en CPU) y peldaño activo.
  Es lo que ocupaba al terminar, no la estimación del planificador.
- **Máquina** (`machine`, de `GET /ocabra/gpus/hardware` y `/ocabra/host/stats`):
  driver, CUDA, límite de potencia aplicado y de fábrica, relojes máximos,
  PCIe, CPU y RAM.

Además, `environment.model.requestSampling` cuenta las combinaciones de
muestreo que mandó el runner (temperatura, top_p/k, `reasoning_effort`,
`enable_thinking` y el resto de `chat_template_kwargs`…).

El ranking añade a la etiqueta de hardware el límite de potencia cuando no es
el de fábrica («RTX 3090 (305 W)») y muestra la cuantización junto al backend;
en ámbar si las notas de una fila salen de cuantizaciones distintas. Los
intentos anteriores a la 0.170.0 no tienen pesos, reparto ni máquina, y un nodo
con una versión anterior tampoco los da: esas partes quedan vacías.

### Paralelismo y consumo

La suite **velocidad** repite un lote de cuatro peticiones (dos entradas cortas
y dos largas) con concurrencia 1, 2, 3 y 4. Cada nivel tiene prefijos propios
para limitar la reutilización de caché. El tiempo del lote mide del envío de la
primera petición a la última respuesta, incluyendo cola, prefill, generación
y latencia de red. La suma de latencias incluye el tiempo de cada solicitud
aunque se solapen. Los tokens de salida divididos por el tiempo del lote dan
el rendimiento agregado. Se informa el TTFT p50 de entradas cortas y largas.

En **Benchmarks → Ejecuciones**, al desplegar el grupo aparecen consumo y
tokens de los intentos terminados, incluidos los reintentos. Tiempo de
petición suma duraciones HTTP. Prefill + generación suma los tiempos del motor
cuando hay telemetría suficiente. La energía de GPU estima el consumo de las
tarjetas asignadas durante el intento a partir de las muestras de potencia del
hub o del nodo. Incluye el consumo base de esas tarjetas. «Parcial» señala
que algunos intentos carecen de esa medida.

### Proveedor con API key

En **Benchmarks → Lanzar → Dónde ejecutar**, elige **Proveedor API**. Pulsa
**Añadir proveedor** e introduce
el nombre, la URL base de la API o el endpoint de chat completions y su clave. Puedes
guardar varios proveedores y cambiar la selección al lanzar o guardar un plan.
La administración de proveedores requiere el rol de administrador del sistema.
Las claves se guardan cifradas. Si editas un endpoint, introduce su clave.
Las ejecuciones anteriores que usaban las variables del hub siguen
disponibles como **Proveedor del entorno** mientras estén configuradas.

Selecciona los modelos del catálogo del proveedor o añade IDs manualmente.
Puedes actualizar el catálogo desde el selector. Elige la suite rápida,
velocidad, documentos, fuentes, mapa de capacidades, IFEval, BFCL, Corrala,
Fulcrum o Escriba LLM.
Criba y Final usan las mismas suites en el hub, en pod y en proveedor. En
Escriba LLM, las llamadas de embeddings siguen en el hub para que el
evaluador use la misma referencia. BFCL, Corrala y Fulcrum necesitan que
el modelo elegido admita las llamadas a herramientas de la suite. El
proveedor debe admitir chat completions, y los
totales de tokens dependen del campo `usage` que devuelva.

Las respuestas pasajeras del proveedor (429, 500, 502, 503, 504 y 529, y los
cortes de conexión) se reintentan en el hub durante unos 10 minutos,
respetando su `Retry-After` (como mucho 120 s) o con esperas de 2 a 180 s; el
runner solo ve la respuesta final. Corrala puntúa un error como respuesta mala,
así que si tras los reintentos sigue fallando más del 2 % de sus peticiones,
el intento se da por fallido en vez de publicar una nota que no mide el modelo
(IFEval y Fulcrum reintentan por su cuenta y BFCL marca sus casos con error).
Los reintentos quedan en `environment.requests.retries`.

Si el proveedor responde 400 a un `reasoning_effort` que el modelo no admite
(`none` o `minimal`; Mistral Large 4 en Nvidia NIM solo acepta `low` en
adelante), el hub repite la petición con `low` y, desde ese momento, manda
`low` directamente. Cuántas peticiones cambiaron queda en
`environment.requests.reasoningEffortDowngrades` y se ve en el entorno del
intento: esa nota mide el modelo con el razonamiento mínimo que admite, no sin
razonar.
