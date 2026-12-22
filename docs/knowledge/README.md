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
