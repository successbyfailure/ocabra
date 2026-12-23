# Batería de rendimiento en el PC del tester (RX 6650 XT, 8 GB)

Instrucciones para el agente de programación que trabaja en el PC del tester. Las pruebas las haces **tú, en local**, con [`bateria.py`](bateria.py). Duran alrededor de 1 hora en total y casi todo es esperar.

**Qué queremos saber:** en una AMD con 8 GB, con el mismo fichero de modelo, qué motor de oCabra va mejor (llama.cpp o RustingStrata), cuánto ayuda MTP y qué frena a cada uno.

El script ya sabe actualizar oCabra, instalar lo que falta, configurar cada prueba, medir, guardar los logs y dejar el modelo como estaba. Tu trabajo es preparar el PC, lanzarlo, vigilarlo, investigar lo que falle y contar el resultado.

## Reglas

- No cambies a mano la configuración de oCabra, los drivers ni el sistema para «mejorar» un número. Si ves algo mejorable, apúntalo en el informe.
- No borres ni muevas datos de oCabra (modelos, backends, base de datos). No copies el modelo: no hay sitio.
- El disco no puede pasar de 80 GB usados. La batería solo añade unos cientos de MB; si falta espacio, para y pregunta al tester.
- La API key no se escribe en el chat, ni en el informe, ni en una línea de comandos.
- No subas nada a Internet. Los resultados los entrega el tester.
- No inventes ni completes medidas: si una prueba no salió, di que no salió.

## 1. Preparar (5 min)

1. Con el tester delante, cierra lo que use la GPU: juegos, LM Studio, Ollama, su RustingStrata suelto. Que nadie use oCabra ni el PC para otra cosa durante la prueba.
2. Descarga el script en una carpeta nueva:

   ```bash
   mkdir -p ~/ocabra-bateria && cd ~/ocabra-bateria
   curl -fsSLO https://raw.githubusercontent.com/successbyfailure/ocabra/main/docs/benchmarks/tester-amd/bateria.py
   touch ocabra_key && chmod 600 ocabra_key
   ```

3. Pide al tester que cree una API key en el panel de oCabra (menú **API Keys**), con su usuario administrador y sin límites, y que la pegue **él o ella** en el fichero `ocabra_key` con un editor.
4. Comprueba:

   ```bash
   python3 bateria.py check
   ```

   No cambia nada. Arregla lo que marque como `MAL` y repite hasta que diga `TODO LISTO`. Si oCabra no está en el puerto 8484, pon delante `OCABRA_URL=http://127.0.0.1:PUERTO`; si el modelo tiene otro nombre, `MODEL=…` (en `start` también).

### Qué se actualiza

Lo hace `start` antes de la primera prueba. `check` te enseña qué versión hay de cada cosa y qué va a cambiar:

| Qué | Versión necesaria | Cómo |
|---|---|---|
| oCabra | 0.218.2 o posterior | Con su propio actualizador; se reinicia una vez |
| llama.cpp de oCabra (`llamacpp_mks`) | `e1cc7c594`, variante Vulkan | Se descarga e instala desde oCabra |
| Backend RustingStrata de oCabra | El que trae oCabra | Se instala si falta (es aparte del que use el tester por su cuenta) |

**No actualices** los drivers, Mesa, el kernel, el modelo ni el RustingStrata del tester.

Solo si `check` avisa de que oCabra no puede actualizarse solo, o `run.log` dice que falló, hazlo a mano **con permiso del tester**, en la carpeta donde está instalado oCabra:

1. `git status --short`. Si hay ficheros modificados, para y pregunta: no los descartes.
2. `git pull --ff-only`
3. Mira `OCABRA_API_IMAGE` y `OCABRA_FRONTEND_IMAGE` en el `.env` (no enseñes el resto del fichero, tiene claves):
   - si apuntan a `ghcr.io/successbyfailure/…`, cambia el número del final por `0.218.2` en las dos (y en `OCABRA_HW_MONITOR_IMAGE` si está) y ejecuta `docker compose pull api frontend && docker compose up -d`;
   - si no están, las imágenes se compilan ahí: `docker compose up -d --build`.
4. Repite `check`: tiene que decir que oCabra ya está en la 0.218.2 o posterior.

Si no funciona a la primera, copia el error y pregunta. Con oCabra entre la 0.217.2 y la 0.218.1 la batería también sirve; dilo en el informe. Con una anterior no arranca. Si falla la instalación de llama.cpp, la batería sigue con el que haya; indica en el informe cuál era.

## 2. Lanzar y vigilar (unos 45 min)

```bash
python3 bateria.py start
```

Vuelve enseguida: la batería sigue sola en segundo plano. **No la ejecutes en primer plano ni esperes con un solo comando largo.** Mira cómo va cada 5 minutos:

```bash
python3 bateria.py status    # código 2: en marcha · 0: terminada · 1: error
```

Mientras corre no lances nada pesado: compite por la CPU y la RAM y estropea la medida. Es normal que oCabra se reinicie una vez (actualización), que la primera carga tarde varios minutos y que el modelo se cargue y descargue muchas veces.

Hace estas pruebas, alternando los motores y con lo más importante primero; si se acaba el tiempo, las últimas se quedan sin hacer:

| Prueba | Motor | Qué mide |
|---|---|---|
| `llama-auto` | llama.cpp | Lo que oCabra configura solo |
| `rs-32k` | RustingStrata | 32k de contexto, sin MTP |
| `llama-32k-1hueco` | llama.cpp | Lo mismo que la anterior, para compararlas |
| `rs-131k-mtp1` | RustingStrata | Lo parecido a como lo usaba el tester |
| `llama-32k-1hueco-mtp2` | llama.cpp | Con MTP |
| `rs-32k-mtp2` | RustingStrata | Lo mismo que la anterior, para compararlas |
| `llama-auto-mtp2` | llama.cpp | Configuración automática con MTP |
| `rs-131k` | RustingStrata | Contexto largo sin MTP |

Cada una lee un texto de unos 5.000 tokens y otro de unos 20.000, y escribe tres respuestas de 400. Si sobra tiempo, repite la mejor de cada motor para ver cuánto varía.

Si hay que cortar: `python3 bateria.py stop` (deja el modelo como estaba). Si se apagó el PC a medias: `python3 bateria.py restore` y otra vez `start`, que se salta lo ya medido.

## 3. Diagnosticar lo que haya fallado

Con la batería terminada, mira `resultados/resumen.md` y, para cada prueba con error o con un número raro, `resultados/run.log` y `resultados/logs/PRUEBA.log`.

- **Una prueba con error:** busca la causa en el log y apunta la línea exacta. Vuelve a lanzar `start` **una sola vez**: repite solo las que fallaron o quedaron pendientes. Si falla igual, déjalo y cuéntalo.
- **La columna «Error o ajuste» dice `moe_cache_mib…` o `ubatch…`:** no cabía a la primera porque el escritorio también gasta VRAM y el script lo ajustó. No es un fallo, pero menciónalo.
- **Una respuesta sin sentido:** mira los campos `sample` en `resultados/results.jsonl`. Si el texto está roto, esa velocidad no vale; dilo.
- **Va lento:** las columnas de GPU, CPU y temperatura son la media mientras escribe. GPU baja con CPU alta indica que manda la parte que va por CPU y RAM. En `results.jsonl` están además los relojes, el enlace PCIe y la RAM libre.
- **`status` dice que no se restauró todo:** ejecuta `python3 bateria.py restore`. Si sigue igual, copia el aviso en el informe y no lo arregles a mano.

## 4. Opcional: RustingStrata suelto (10 min)

Solo si el tester ya lo tiene instalado y queda tiempo. Sirve para saber si oCabra lo arranca peor que a mano. Con la batería terminada:

1. Busca el modelo de oCabra y ábrelo desde ahí, en solo lectura: `find / -xdev -name 'Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-0000*-of-00002.gguf' 2>/dev/null` (se indica el primero de los dos ficheros).
2. Arráncalo con Vulkan, 131072 de contexto, KV en q8 y `--mtp 1`, y mide con el mismo cliente:

   ```bash
   python3 bateria.py external http://127.0.0.1:PUERTO/v1 MODELO rs-suelto-131k-mtp1
   ```

   Si su servidor pide clave, va en la variable `EXTERNAL_API_KEY`.
3. Ciérralo y apunta su versión y la línea de comandos. Compáralo con `rs-131k-mtp1`. Si no carga ese modelo, copia el error; no lo sustituyas por otro.

## 5. Entregar (5 min)

1. `python3 bateria.py pack` crea un `resultados-ocabra-….tar.gz`. Contiene medidas, el principio de cada respuesta (los prompts son del script), datos del equipo y logs de los motores; la API key no.
2. Escribe al tester un informe corto con:
   - la tabla de `resultados/resumen.md`;
   - qué motor gana en lectura y en escritura, comparando `rs-32k` con `llama-32k-1hueco` y `rs-32k-mtp2` con `llama-32k-1hueco-mtp2`;
   - qué falló o se quedó sin medir, con la línea del log;
   - lo que creas que frena a cada motor, separando lo que has medido de lo que supones;
   - si el modelo quedó como estaba.
3. Pide al tester que mande el informe y el `.tar.gz`, que borre la API key en el panel y borra tú el fichero `ocabra_key`.

Quedan instalados el backend RustingStrata (unos 240 MB) y un modelo de prueba, `rustingstrata/tester-bench`, que usa el mismo fichero que el de llama.cpp. **No lo borres desde el panel**: podría llevarse el fichero del modelo.

## Segunda tanda (23-12-2026 en adelante): #55 y #35

Una sola ventana de una hora. Resuelve dos cosas (el porqué y qué se decide con cada resultado está en [`tanda2.md`](tanda2.md)):

- **backends#55:** por qué no carga el preset automático de Qwen4-35B (`ErrorDeviceLost`). Se carga el mismo preset cambiando **solo** `mmap`, dos veces cada uno y alternando, más una pareja con el preset de MTP y otra con ROCm. Mientras carga se mide cada 0,25 s VRAM, **GTT** (`mem_info_gtt_*`), RAM libre y RAM bloqueada, y se guarda el log del worker y lo nuevo del log del kernel.
- **backends#35:** llama.cpp con Vulkan frente a ROCm, mismo modelo y mismo preset: un modelo pequeño que cabe entero en la GPU (el script elige el mayor de `llamacpp_mks` de menos de 5,5 GB; otro con `SMALL_MODEL=…`) y el Qwen4-35B con 32k y un hueco (expertos en RAM). La versión de Mesa y de ROCm queda en el resumen.

Los casos están en [`tanda2.json`](tanda2.json); no hace falta tocarlo. Descarga también ese fichero:

```bash
cd ~/ocabra-bateria
curl -fsSLO https://raw.githubusercontent.com/successbyfailure/ocabra/main/docs/benchmarks/tester-amd/bateria.py
curl -fsSLO https://raw.githubusercontent.com/successbyfailure/ocabra/main/docs/benchmarks/tester-amd/tanda2.json
export OCABRA_API_KEY="$(cat ocabra_key)"     # o deja solo el fichero ocabra_key: también vale
python3 bateria.py check --casos tanda2.json
python3 bateria.py start --casos tanda2.json
python3 bateria.py status                      # cada 5 minutos; sigue con la última tanda lanzada
```

Resultados en `resultados-tanda2/` (la primera tanda sigue en `resultados/`, no se mezclan). Dura unos 30 minutos; topes: 50 minutos en total y 8 por caso (`BUDGET_MIN=…` cambia el total).

Qué esperar, para no confundirlo con un fallo de la batería:

- **Los casos `n55-nommap-*` y `n55-mtp2-nommap` pueden no cargar.** Es lo que se está midiendo: el script lo apunta y sigue. Tras cada fallo espera a que la GPU vuelva a estar vacía (hasta 90 s) y lo anota en `recuperacion`. No los relances a mano.
- **oCabra cambia dos veces de build** (ROCm → Vulkan → ROCm). Al final vuelve a la que había.
- `check` avisa si no puede leer el log del kernel sin root. En ese caso, al acabar, pide al tester `sudo dmesg -T | tail -n 400` y guárdalo en `resultados-tanda2/logs/kernel-sudo.txt` antes de `pack`.
- Si `check` dice que no hay modelo pequeño, la comparación «entero en GPU» se salta y queda la del 35B. No descargues uno sin permiso del tester.

Qué contar en el informe: las dos tablas de `resultados-tanda2/resumen.md` («Cargas y memoria» es la de #55), y para cada caso que no cargó la línea exacta del log del worker (`logs/CASO.log`) y del kernel (`logs/CASO.kernel.log`), el **GTT máximo frente al GTT total** y la RAM libre mínima. Para #35, Vulkan frente a ROCm en lectura 5k, lectura 20k y escritura, con el modelo pequeño y con el 35B, y si los dos casos de cada pareja acabaron con el mismo reparto (columna «Error o ajuste»).

Reanudar, parar y restaurar funcionan igual que en la primera tanda (`stop`, `restore`, `start --casos tanda2.json` otra vez: se salta lo ya hecho y repite una vez lo que falló de forma inesperada). El script nunca borra modelos (no hace DELETE) y tapa la API key con `***` en todo lo que escribe; `pack` se niega a empaquetar si la encontrara.

Pruebas en seco del script, sin GPU (contra una API falsa): `python3 -m unittest docs/benchmarks/tester-amd/test_bateria.py`.

### Primera tanda, segunda parte (opcional, la antigua `--extra`)

`python3 bateria.py start --extra` prueba otros ajustes de llama.cpp y la versión ROCm. Hasta 75 minutos. La sustituye `tanda2.json`.
