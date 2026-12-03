# Fuentes de datos para entrenar tool calling

Revisión del 2026-12-03 sobre las fichas de Hugging Face, los artículos y los
repositorios de cada dataset (sin descargar los datos de entrenamiento). Las
filas son las que publica Hugging Face (datasets-server), no las declaradas.
Lo que dicen los autores y no hemos contrastado está marcado.

Objetivo: las debilidades medidas en la Final de gemma4:12b (BFCL v4):
llamadas en **paralelo** (71,5 %) y **saber no llamar** / irrelevancia
(72,5 %); de segunda, tool use multiturno.

Licencia: **C** = uso comercial permitido · **NC** = solo no comercial ·
**?** = dudosa (generador sin documentar o salidas de un modelo cuyos términos
pueden prohibir entrenar con ellas).

## Mezcla elegida

Receta `tool-calling-v1` (`backend/training/recipes/tool-calling-v1.json`).
Unos 30–60k ejemplos, con un 30–40 % de «no llamar o preguntar».

| Fuente | Qué aporta | Licencia |
|---|---|---|
| [`birgermoell/openeurollm-tool-use-v1`](https://huggingface.co/datasets/birgermoell/openeurollm-tool-use-v1) | Base. 158.703 ejemplos en formato OpenAI con categorías etiquetadas: paralelo 12.014, pedir el dato que falta 19.542, «no puedo» 13.214, no hace falta llamar 11.193, multiturno 20.778, multistep 18.832. 10.418 traducidos a 16 idiomas europeos (incluido español) con Gemma-4-31B. Excluye a propósito APIGen-MT, xLAM, τ-train y BUTTON. Declara decontaminación por 13-gramas contra BFCL y el test de When2Call (*declarado, sin contrastar*). | C, por fila |
| [`nvidia/When2Call`](https://huggingface.co/datasets/nvidia/When2Call) (solo `train_sft`) | Cuándo llamar, cuándo preguntar el dato y cuándo decir que no se puede (15.000). `train_pref` (9.000 pares) queda para una pasada DPO. **Su test sale de BFCL v2 Live: nunca entrenar con él.** openeurollm ya incluye ~14,8k: deduplicar. | CC-BY-4.0 |
| [`Agent-Ark/Toucan-1.5M`](https://huggingface.co/datasets/Agent-Ark/Toucan-1.5M) (subconjuntos `SFT` e `irrelevant`) | Paralelo e irrelevancia con ejecución real sobre 495 servidores MCP; generado con modelos abiertos (Qwen3-32B, Kimi-K2, GPT-OSS-120B). | Apache-2.0 |
| [`nvidia/Nemotron-SFT-Agentic-v4`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4) (`tool_calling`, filtrado por `parallel_tool_calls`) | Paralelo y multistep (549.605 en `tool_calling`); generado con Qwen3.5-397B y GLM-5.2. | OpenMDW-1.1 (C) |

Siempre se hace una **decontaminación propia** por n-gramas contra BFCL v4
(incluida la categoría live), además de la que declaren las fuentes.

## Otras fuentes revisadas

| id | Tamaño | Licencia y generación | Paralelo / Irrelevancia / Multiturno | Riesgo BFCL | Decisión |
|---|---|---|---|---|---|
| [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | 60.000 | CC-BY-4.0, pero la ficha añade «research purposes only». DeepSeek-V2-Chat y Mixtral-8x22B. | Sí / No / No | Medio: APIs de ToolBench, funciones «inspired by» las de BFCL, sin decontaminación | Descartado en crudo |
| [`MadeAgents/xlam-irrelevance-7.5k`](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k) | 7.500 | CC-BY-4.0 (derivado de xLAM) | No / Sí / No | Medio | Descartado en crudo |
| [`Team-ACE/ToolACE`](https://huggingface.co/datasets/Team-ACE/ToolACE) | 11.300 | Apache-2.0; generador sin nombrar | Sí / Sí / Sí | Bajo-medio; su prompt de sistema es el de BFCL | Opcional |
| [`Salesforce/APIGen-MT-5k`](https://huggingface.co/datasets/Salesforce/APIGen-MT-5k) | 5.000 | **NC**, parte con GPT-4o | ? / ? / Sí | Alto para τ-bench | Descartado |
| [`glaiveai/glaive-function-calling-v2`](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | 112.960 | Apache-2.0; generador sin documentar (?) | Casi solo una llamada / parcial / Sí | Bajo | Descartado (formato viejo) |
| [`NousResearch/hermes-function-calling-v1`](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | ~11,6k | Apache-2.0; generador sin documentar; incluye glaive (?) | Sí / poco / Sí | Bajo | Descartado |
| [`nvidia/Nemotron-SFT-Agentic-v2`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v2) | 991.900 | CC-BY-4.0; DeepSeek-V3.2 y GLM-4.6 | ? / ? / Sí | Sin decontaminación declarada | Reserva para multiturno (`customer_service`) |
| [`nvidia/Nemotron-Agentic-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Agentic-v1) | 335.122 | CC-BY-4.0; Qwen3 y GPT-OSS | ? / ? / Sí | Sin decontaminación declarada | Reserva |
| [`nvidia/Nemotron-Post-Training-Dataset-v1`](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v1) (`tool_calling`) | 310.051 | CC-BY-4.0; DeepSeek-R1 y Qwen3-235B | ? / ? / Sí | Sin decontaminación declarada | Reserva |
| [`Nanbeige/ToolMind`](https://huggingface.co/datasets/Nanbeige/ToolMind) | 368.611 | Apache-2.0, pero `open_datasets` reprocesa APIGen-MT (NC), τ-bench y BUTTON | ? / vía When2Call / Sí | Contamina τ-bench | Solo `graph_syn_datasets`, si acaso |
| [`Emulated-Inc/tool-decision-training-pool`](https://huggingface.co/datasets/Emulated-Inc/tool-decision-training-pool) | 237.337 | CC-BY-4.0 por fila; incluye glaive (?) | No / Sí / No | Medio: incluye MASSIVE-Agents | Descartado |
| [`unaidedelf87777/parallel-function_calling-10k`](https://huggingface.co/datasets/unaidedelf87777/parallel-function_calling-10k) | 26.525 | CC-BY-4.0, respuestas de GPT-4o-mini (?) | Sí / No / poco | Medio (sale de xLAM) | Descartado |
| [`argilla/Synth-APIGen-v0.1`](https://huggingface.co/datasets/argilla/Synth-APIGen-v0.1) | 49.402 | Apache-2.0; Llama-3.1-70B y Qwen2.5-72B | Sí / Sí / No | Bajo | Reserva |
| ToolBench (no oficial en HF) | 187.542 | Generado con gpt-3.5-turbo (?) | No / poco / Sí | Medio | Descartado |
| [BUTTON](https://github.com/PKU-Baichuan-MLSystemLab/BUTTON) (solo GitHub) | ~8k | CC-BY-4.0 según el repo; generador sin documentar | Sí / No / Sí | — | Descartado |
| [`Bluckr/function-calling-assistant-spanish-pofi-v2`](https://huggingface.co/datasets/Bluckr/function-calling-assistant-spanish-pofi-v2) | 6.993 | «uso-libre», sin texto claro | No / No / No | — | Descartado (calidad) |

Son benchmarks, no datos de entrenamiento: `AmazonScience/massive-agents`,
`bytedance-research/ToolHop`, `MadeAgents/HammerBench`.

## Sin verificar

- El modelo generador de glaive v2, Hermes, ToolACE, BUTTON y la parte
  sintética de ToolMind.
- Las proporciones de paralelo e irrelevancia de xLAM, Toucan, ToolACE y
  Nemotron v1/v2.
- Los términos de uso de las salidas de Gemma-4-31B (traducciones de
  openeurollm).
- Las cifras y la decontaminación que declara openeurollm.
- El sondeo de contaminación fue pequeño (20 casos de BFCL v3 contra ToolACE y
  glaive, sin coincidencias literales): es un indicio, no una garantía.

## Referencias

[APIGen](https://arxiv.org/html/2406.18518) ·
[ToolACE](https://arxiv.org/html/2409.00920v2) ·
[When2Call (NAACL 2025)](https://aclanthology.org/2025.naacl-long.174/) ·
[Hammer](https://arxiv.org/html/2410.04587) ·
[Toucan](https://arxiv.org/html/2510.01179) ·
[ToolMind](https://arxiv.org/abs/2511.15718) ·
[MASSIVE-Agents](https://preview.aclanthology.org/dashboard/2025.findings-emnlp.1099)
