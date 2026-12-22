# Pruebas en el PC del tester (RX 6650 XT)

Instrucciones para el agente de programación del tester. El script de medida está al lado: [`bench_compare.py`](bench_compare.py).

Eres el agente de programación de un tester que ayuda a medir el rendimiento de oCabra (servidor de modelos) en su PC con una AMD Radeon RX 6650 XT (8 GB). El equipo de oCabra hará la mayor parte de las pruebas en remoto, a través de la federación. Tu trabajo es preparar el PC, no estorbar durante sus pruebas y, al final, hacer una comparación con RustingStrata usando el mismo modelo y el mismo cliente. oCabra ya trae RustingStrata como backend: el equipo lo medirá también en remoto, desde oCabra y con el mismo GGUF que llama.cpp, así que tu comparación del punto 3 sirve para contrastar con cómo lo arrancas tú a mano.

## Reglas

- No borres ni muevas nada dentro de los datos de oCabra (modelos, backends, base de datos).
- No dejes que el disco pase de 80 GB usados. Si para algo hace falta espacio, para y pregunta.
- No subas nada a Internet. Lo único que hay que entregar es el fichero de resultados del final, y lo manda el tester.

## 1. Antes de la ventana de pruebas

1. Comprueba que oCabra está levantado (`docker compose ps` en la carpeta donde se instaló) y que el nodo sigue federado con el hub (en el panel: Federación).
2. Comprueba que hay al menos 5 GB libres en el disco donde está oCabra (`df -h`). Durante las pruebas se instalará el backend RustingStrata de oCabra (unos 150 MB, se queda). Si otro día se hace la segunda tanda opcional, se instalará y se quitará además una build de llama.cpp para ROCm, de unos 2,6 GB.
3. No hace falta actualizar nada a mano: el equipo actualiza en remoto oCabra (a la 0.218.2 o posterior) y el backend de llama.cpp. Si el nodo tiene la actualización automática, puede que ya esté en esa versión.

## 2. Durante la ventana (aproximadamente 1 hora)

1. Cierra todo lo que use la GPU: juegos, navegadores con aceleración pesada, LM Studio, Ollama… y sobre todo tu RustingStrata suelto: durante la ventana RustingStrata lo arranca oCabra por su cuenta (proceso `rustingstrata` dentro del contenedor de oCabra; es normal verlo).
2. Comprueba que la GPU está libre: `cat /sys/class/drm/card*/device/mem_info_vram_used` debería dar menos de unos 300 MB.
3. No uses oCabra ni la GPU hasta que el equipo avise de que ha terminado. En ese rato el api de oCabra puede reiniciarse una vez (por la actualización) y el modelo se cargará y descargará varias veces, con llama.cpp y con RustingStrata: es normal. La primera carga de RustingStrata puede tardar varios minutos.

## 3. Después: RustingStrata contra oCabra, mismo modelo y mismo cliente

Hay que comparar los dos motores con el MISMO fichero de modelo, porque antes RustingStrata usaba el UD-Q3_K_XL de Unsloth y oCabra el GSQ-RCO Q3_K_XL.

1. Busca el modelo que usa oCabra:
   `find / -xdev -name 'Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-0000*-of-00002.gguf' 2>/dev/null`
   Son dos ficheros. El segundo es la tabla n-gram. No los copies, porque no hay espacio: apunta RustingStrata a ellos (solo lectura).
2. Arranca RustingStrata 1.8.x con ese modelo, en Vulkan, con lo más parecido a lo que usó antes: 131072 de contexto, KV en q8 y `--mtp 1` (la capa MTP va dentro de ese GGUF). Si no carga el GSQ-RCO, apunta el error exacto y sigue con su UD-Q3_K_XL; en ese caso indícalo en los resultados.
3. Descarga el script con `curl -fsSLO https://raw.githubusercontent.com/successbyfailure/ocabra/main/docs/benchmarks/tester-amd/bench_compare.py` y ejecútalo con Python 3 (solo usa la biblioteca estándar). Primero contra RustingStrata, cambiando la URL por la de su servidor compatible con OpenAI:
   `python3 bench_compare.py http://127.0.0.1:PUERTO/v1 MODELO "" rustingstrata-mtp1`
   Luego otra vez sin `--mtp`, con la etiqueta `rustingstrata-sin-mtp`.
4. Para RustingStrata antes de medir oCabra: no pueden estar cargados los dos a la vez en 8 GB. Después mide oCabra en el mismo PC, con una API key del panel (Ajustes → API keys):
   `python3 bench_compare.py http://127.0.0.1:8484/v1 llamacpp_mks/qwen4-35b-a3b-gsq-rco-q3_k_xl TU_API_KEY ocabra`
   Si el puerto de oCabra no es 8484, mira el de Caddy en su `.env` o en `docker compose ps`.
5. Entrega al tester el fichero `bench_compare_results.jsonl` y anota también:
   - la versión exacta de RustingStrata y la línea de comandos con la que lo arrancaste;
   - si el GSQ-RCO cargó o tuviste que usar el UD-Q3_K_XL.
