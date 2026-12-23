# Prompt para el agente del PC del tester (segunda tanda)

Copiar desde la línea siguiente:

---

Vas a pasar la segunda tanda de pruebas de oCabra en este PC (VM con la RX 6650 XT, 24 GB de RAM). Las instrucciones completas están en https://github.com/successbyfailure/ocabra/blob/main/docs/benchmarks/tester-amd/README.md, sección «Segunda tanda». Léelas enteras antes de empezar, y también el apartado «Reglas» del principio. Para qué sirve cada caso está en `tanda2.md`, en la misma carpeta.

Qué haces:

1. Con el tester delante, cierra lo que use la GPU y comprueba que no se esté usando oCabra.
2. En `~/ocabra-bateria`, descarga `bateria.py` y `tanda2.json` como indica el README. Sustituyen al `bateria.py` de la otra vez y no borran `resultados/`.
3. La API key: pide al tester que cree una nueva en el panel (API Keys, administrador, sin límites) y que la pegue él o ella en `ocabra_key` (`chmod 600`). No la escribas en el chat, ni en un comando, ni en el informe.
4. Lanza `python3 bateria.py check --casos tanda2.json` hasta que diga `TODO LISTO`. Copia en el informe lo que dice de memoria (GTT total, RAM) y qué modelo pequeño ha elegido.
5. Lanza `python3 bateria.py start --casos tanda2.json`. Vuelve enseguida. Luego, cada 5 minutos, `python3 bateria.py status`. Dura unos 30 minutos y tiene un tope de 50. Mientras corre, no lances nada pesado.
6. Algunos casos `n55-…nommap` pueden **no cargar a propósito**: es lo que se mide. No los repitas ni cambies nada para que carguen.
7. Si se corta (el PC se apaga o `status` dice CORTADA): `python3 bateria.py restore` y después `start --casos tanda2.json` otra vez, que sigue por donde iba. Para pararla, `python3 bateria.py stop`.
8. Si `check` avisó de que no puede leer el log del kernel, pide al tester `sudo dmesg -T | tail -n 400 > resultados-tanda2/logs/kernel-sudo.txt`.
9. `python3 bateria.py pack` y un informe corto con:
   - las dos tablas de `resultados-tanda2/resumen.md`;
   - para cada caso que no cargó, la línea exacta del log del worker y del kernel, el GTT máximo frente al total y la RAM libre mínima;
   - Vulkan frente a ROCm (lectura 5k, lectura 20k y escritura, con el modelo pequeño y con el 35B), con las versiones de Mesa y ROCm;
   - si `status` terminó con «nodo restaurado».

   Separa lo medido de lo que supones, y no completes medidas que no salieron.
10. Al terminar, el tester manda el informe y el `.tar.gz`, borra la API key en el panel, y tú borras `ocabra_key`.

No actualices drivers, Mesa, kernel ni modelos. No borres modelos desde el panel. No subas nada a Internet. Si algo no está claro o falta espacio en disco, para y pregunta al tester.
