#!/usr/bin/env python3
"""Mismo cliente y mismos prompts para cualquier servidor compatible con OpenAI.

Mide desde el cliente, en streaming: la lectura del prompt (tokens del prompt
entre el tiempo hasta el primer token) y la generación (tokens generados entre
el tiempo desde el primer token hasta el final). Uso:
    python3 bench_compare.py BASE_URL MODELO API_KEY ETIQUETA
"""
import json, random, sys, time, urllib.request

BASE, MODEL, KEY, LABEL = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3], sys.argv[4]
PARA = ("La memoria de vídeo de una tarjeta gráfica es un recurso limitado que se reparte entre los "
        "pesos del modelo, la caché de claves y valores, y los búferes de cálculo intermedios. Cuando "
        "un modelo de mezcla de expertos no cabe, una parte de los expertos se queda en la RAM del "
        "sistema y se transfiere bajo demanda por el bus PCIe. ")
GEN = [
    "Escribe en Python una clase LRUCache completa con get, put y tests unitarios con unittest. Solo código.",
    "Explica paso a paso, con detalle, cómo funciona el protocolo TCP desde el handshake hasta el cierre.",
    "Escribe un relato corto original de unas 400 palabras sobre un faro abandonado.",
]

def chat(content, max_tokens):
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0.6, "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {KEY}"} if KEY else {})})
    t0 = time.time(); first = None; usage = {}; chunks = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    chunks += 1
                    if first is None:
                        first = time.time()
    end = time.time(); first = first or end
    pt = usage.get("prompt_tokens"); ct = usage.get("completion_tokens") or chunks
    return {"prompt_tokens": pt, "completion_tokens": ct, "ttft_s": round(first - t0, 2),
            "pp_tps": round(pt / (first - t0), 1) if pt else None,
            "tg_tps": round((ct - 1) / (end - first), 1) if ct and ct > 1 and end > first else None}

out = open("bench_compare_results.jsonl", "a")
def save(kind, res):
    rec = {"label": LABEL, "kind": kind, "t": time.time(), **res}
    print(rec, flush=True); out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()

chat("Hola", 8)  # calentar
for n in (5000, 20000):
    msg = f"[{random.random()}] " + PARA * (n // 60) + "\nResume lo anterior en una frase."
    save(f"pp{n}", chat(msg, 32))
for i, p in enumerate(GEN):
    save(f"tg{i}", chat(p, 400))
