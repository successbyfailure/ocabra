# Conocimiento del proyecto

Lo que se ha aprendido trabajando en este proyecto: por qué algo es así, cómo
se hace algo, qué falla, dónde está algo. Una entrada por cosa, en
`docs/knowledge/<tema>.md`; este índice lo genera el script y sólo lista las
vigentes. Léelo al empezar una tarea; abre una entrada sólo si te hace falta.

- Dentro de Fulcrum: `knowledge_search`, `knowledge_show`, `knowledge_add`,
  `knowledge_update`. Fuera: `python3 .fulcrum/bin/knowledge --help`.
- Tipos: `aprendizaje` (por qué es así), `receta` (cómo se hace), `problema`
  (algo que falla y no es una tarea), `decision` (enlaza su ADR) y
  `referencia` (dónde está algo).
- Escribe en el momento en que aprendes algo que costó encontrar, y corrige o
  marca obsoleta una entrada en cuanto veas que ya no es cierta. No edites
  este índice a mano.

## backends (`backends`)

- backends#1 [aprendizaje] GPUs AMD sin ROCm: todo sale de sysfs y fdinfo
- backends#2 [aprendizaje] Vulkan en llama.cpp: --device usa nombres globales
- backends#3 [aprendizaje] Build ROCm de llama.cpp portable: rocm/dev-ubuntu-22.04 + rocBLAS/hipBLASLt filtrados
- backends#4 [aprendizaje] Diagnosticar un nodo federado desde el hub sin el panel
- backends#5 [referencia] Fork llamacpp_mks: dónde vive y qué commit se publica

## Operar en producción (hub compartido) (`operacion`)

- operacion#1 [problema] No matar procesos por nombre en el hub: la api corre con el mismo uid que el usuario
- operacion#2 [aprendizaje] Los ajustes del panel sólo existen dentro del proceso api
- operacion#3 [aprendizaje] Un modelo de prueba en el hub puede expulsar a los de producción
- operacion#4 [problema] docker-agent sigue viendo el docker-compose.yml y el .env viejos tras editarlos
- operacion#5 [aprendizaje] La api no tiene socket de Docker ni root: lo de Docker va por docker-agent
- operacion#6 [receta] Trabajos de horas desde una sesión: en un contenedor propio
- operacion#7 [problema] La salida larga no va a /tmp: llena el tmpfs y deja la shell sin espacio
- operacion#8 [problema] API de modelos: POST sobre uno existente no cambia nada y DELETE borra los ficheros

## Tests (`tests`)

- tests#1 [receta] Correr la suite de backend con y sin Postgres
- tests#2 [problema] Trampas que hacen fallar un test sin que el código esté roto
