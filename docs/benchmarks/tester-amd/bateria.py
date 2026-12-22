#!/usr/bin/env python3
"""Batería de oCabra para el PC del tester. Un solo fichero, solo biblioteca estándar.

    python3 bateria.py check              comprueba que todo está listo (no cambia nada)
    python3 bateria.py start [--extra]    lanza la batería en segundo plano (~45 min) y vuelve enseguida
    python3 bateria.py status             por dónde va (código 0 terminada, 2 en marcha, 1 error)
    python3 bateria.py stop               la para y deja el nodo como estaba
    python3 bateria.py restore            solo dejar el nodo como estaba
    python3 bateria.py external URL MODELO ETIQUETA   mide otro servidor compatible con OpenAI
    python3 bateria.py pack               junta los resultados en un .tar.gz

La API key de oCabra (rol administrador del sistema) se lee de OCABRA_API_KEY o
del fichero ``ocabra_key`` de esta carpeta; nunca se imprime ni se guarda en los
resultados. Otras variables: OCABRA_URL (http://127.0.0.1:8484), MODEL.

Los prompts son sintéticos. Se guardan medidas, el principio de cada respuesta
(para ver si es texto normal) y el log del motor de cada prueba.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("RESULTS_DIR", HERE / "resultados"))
URL = os.environ.get("OCABRA_URL", "http://127.0.0.1:8484").rstrip("/")
MODEL = os.environ.get("MODEL", "llamacpp_mks/qwen4-35b-a3b-gsq-rco-q3_k_xl")
RS_MODEL = "rustingstrata/tester-bench"
BACKEND = MODEL.split("/", 1)[0]
WANT_VERSION, MIN_VERSION = "0.218.2", "0.217.2"
LLAMA_VERSION = os.environ.get("LLAMA_VERSION", "e1cc7c594")
FLAVOR = os.environ.get("FLAVOR", "vulkan")
BUDGET_MIN = float(os.environ.get("BUDGET_MIN", "42"))
KEEP_FREE_MIN = 6  # no empieza una prueba con menos de esto por delante

MTP2 = {"spec_type": "draft-mtp", "draft_n": 2}
# Motores alternados y lo importante primero: si se acaba el tiempo, las parejas
# comparables (mismo contexto, una petición, con y sin MTP) ya están medidas.
PLAN = [
    {"label": "llama-auto", "engine": "llama"},
    {"label": "rs-32k", "engine": "rs", "rs": {"ctx_size": 32768}},
    {"label": "llama-32k-1hueco", "engine": "llama", "fixed": 32768},
    {"label": "rs-131k-mtp1", "engine": "rs", "rs": {"ctx_size": 131072, "mtp": 1}},
    {"label": "llama-32k-1hueco-mtp2", "engine": "llama", "fixed": 32768, "spec": MTP2},
    {"label": "rs-32k-mtp2", "engine": "rs", "rs": {"ctx_size": 32768, "mtp": 2}},
    {"label": "llama-auto-mtp2", "engine": "llama", "spec": MTP2},
    {"label": "rs-131k", "engine": "rs", "rs": {"ctx_size": 131072}},
]
EXTRA = [
    {"label": "llama-ub2048", "engine": "llama", "place": {"ubatch_size": 2048}},
    {"label": "llama-cache1024", "engine": "llama", "place": {"moe_cache_mib": 1024}},
    {"label": "llama-cache4096", "engine": "llama", "place": {"moe_cache_mib": 4096}},
    {"label": "llama-mmap", "engine": "llama", "place": {"mmap": True}},
    {"label": "llama-ram-fija", "engine": "llama", "place": {"mmap": False}},
    {"label": "llama-auto-rocm", "engine": "llama", "flavor": "rocm"},
    {"label": "llama-32k-1hueco-mtp2-rocm", "engine": "llama", "flavor": "rocm", "fixed": 32768, "spec": MTP2},
]
PARA = (
    "La memoria de vídeo de una tarjeta gráfica es un recurso limitado que se reparte entre los "
    "pesos del modelo, la caché de claves y valores, y los búferes de cálculo intermedios. Cuando "
    "un modelo de mezcla de expertos no cabe, una parte de los expertos se queda en la RAM del "
    "sistema y se transfiere bajo demanda por el bus PCIe. "
)
GEN = [
    "Escribe en Python una clase LRUCache completa con get, put y tests unitarios con unittest. Solo código.",
    "Explica paso a paso, con detalle, cómo funciona el protocolo TCP desde el handshake hasta el cierre.",
    "Escribe un relato corto original de unas 400 palabras sobre un faro abandonado.",
]


class Stop(BaseException):
    """La batería se para (SIGTERM)."""


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def at_least(have, want: str) -> bool:
    try:
        return tuple(map(int, str(have).split("."))) >= tuple(map(int, want.split(".")))
    except ValueError:
        return False


# --- HTTP -------------------------------------------------------------------


def api_key() -> str:
    key = os.environ.get("OCABRA_API_KEY", "").strip()
    file = HERE / "ocabra_key"
    if not key and file.is_file():
        key = file.read_text().strip()
    return key


def req(method: str, path: str, body=None, timeout: float = 120, raw: bool = False):
    """``(código, respuesta)``; código 0 si no hay conexión."""
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(URL + path, data=data, method=method)
    r.add_header("Authorization", "Bearer " + api_key())
    r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            code, text = resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        code, text = exc.code, exc.read().decode("utf-8", "replace")
    except (OSError, urllib.error.URLError) as exc:
        return 0, {"error": f"sin conexión: {exc}"}
    if raw:
        return code, text
    try:
        return code, json.loads(text)
    except ValueError:
        return code, {"raw": text[:500]}


def get(path: str):
    return req("GET", path)[1]


def quote(model_id: str) -> str:
    return urllib.parse.quote(model_id, safe="")


# --- Vigilancia del equipo ----------------------------------------------------


def _read(path) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def amd_card() -> str | None:
    cards = [c for c in glob.glob("/sys/class/drm/card[0-9]*/device") if _read(c + "/vendor") == "0x1002"]
    return max(cards, key=lambda c: int(_read(c + "/mem_info_vram_total") or 0), default=None)


def _cpu_times() -> tuple[int, int]:
    v = [int(x) for x in (_read("/proc/stat") or "cpu 0").splitlines()[0].split()[1:9]]
    return sum(v), sum(v) - sum(v[3:5])


def _dpm(card: str, name: str) -> str | None:
    cur = [x for x in (_read(f"{card}/{name}") or "").splitlines() if x.endswith("*")]
    return cur[0].split(":", 1)[1].strip(" *") if cur else None


class Watch:
    """Muestrea GPU, CPU y RAM cada segundo; ``cut()`` resume desde la última vez."""

    def __init__(self) -> None:
        self.card, self.rows, self.last = amd_card(), [], _cpu_times()
        self.hwmon = next(iter(glob.glob((self.card or "/nada") + "/hwmon/hwmon*")), "/nada")
        self.done = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while not self.done.wait(1):
            total, busy = _cpu_times()
            row = {"cpu_pct": round(100 * (busy - self.last[1]) / max(1, total - self.last[0]), 1)}
            self.last = (total, busy)
            for line in (_read("/proc/meminfo") or "").splitlines():
                if line.startswith("MemAvailable"):
                    row["ram_free_mb"] = int(line.split()[1]) // 1024
            if self.card:
                for key, path, div in (
                    ("gpu_pct", self.card + "/gpu_busy_percent", 1),
                    ("vram_mb", self.card + "/mem_info_vram_used", 1 << 20),
                    ("gtt_mb", self.card + "/mem_info_gtt_used", 1 << 20),
                    ("temp_c", self.hwmon + "/temp1_input", 1000),
                    ("watts", self.hwmon + "/power1_average", 10**6),
                ):
                    v = _read(path)
                    if v and v.lstrip("-").isdigit():
                        row[key] = int(v) // div
                for key in ("sclk", "mclk", "pcie"):
                    row[key] = _dpm(self.card, "pp_dpm_" + key)
            self.rows.append(row)

    def cut(self) -> dict:
        rows, self.rows = self.rows, []
        out = {}
        for k in ("gpu_pct", "cpu_pct", "vram_mb", "gtt_mb", "temp_c", "watts", "ram_free_mb"):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                out[k] = {"media": round(sum(v) / len(v), 1), "max": max(v), "min": min(v)}
        for k in ("sclk", "mclk", "pcie"):
            v = [r[k] for r in rows if r.get(k)]
            if v:
                out[k] = max(set(v), key=v.count)
        return out


def system_info() -> dict:
    info = {"kernel": os.uname().release, "cpus": os.cpu_count()}
    cpu = [x for x in (_read("/proc/cpuinfo") or "").splitlines() if x.startswith("model name")]
    info["cpu"] = cpu[0].split(":", 1)[1].strip() if cpu else None
    mem = [x for x in (_read("/proc/meminfo") or "").splitlines() if x.startswith(("MemTotal", "SwapTotal"))]
    info["mem"] = [" ".join(x.split()) for x in mem]
    info["governor"] = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    card = amd_card()
    if card:
        info["pcie"] = [_read(f"{card}/{n}") for n in ("current_link_speed", "current_link_width", "max_link_speed")]
        info["power_profile"] = _read(card + "/power_dpm_force_performance_level")
    info["disk_free_gb"] = shutil.disk_usage(HERE).free // 10**9
    return info


# --- Medida ---------------------------------------------------------------------


def chat(base: str, key: str, model: str, content: str, max_tokens: int) -> dict:
    """Una petición en streaming. Todo se mide desde el cliente, igual para cualquier motor."""
    body = {
        "model": model, "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
        "temperature": 0.6, "stream": True, "stream_options": {"include_usage": True},
        "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False},
    }
    r = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode())
    r.add_header("Content-Type", "application/json")
    if key:
        r.add_header("Authorization", "Bearer " + key)
    t0, first, usage, timings, text, chunks = time.time(), None, {}, {}, "", 0
    try:
        with urllib.request.urlopen(r, timeout=600) as resp:
            for line in resp:
                line = line.decode("utf-8", "replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("error"):
                    raise RuntimeError(str(d["error"])[:300])
                usage, timings = d.get("usage") or usage, d.get("timings") or timings
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning")
                    if piece:
                        first, chunks, text = first or time.time(), chunks + 1, text + piece
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:300]}") from exc
    end = time.time()
    first = first or end
    n_in, n_out = usage.get("prompt_tokens"), usage.get("completion_tokens") or chunks
    return {
        "prompt_tokens": n_in, "completion_tokens": n_out, "ttft_s": round(first - t0, 2),
        "pp_tps": round(n_in / (first - t0), 1) if n_in and first > t0 else None,
        "tg_tps": round((n_out - 1) / (end - first), 1) if n_out > 1 and end > first else None,
        "timings": {k: timings.get(k) for k in (
            "prompt_per_second", "predicted_per_second", "draft_n", "draft_n_accepted")} if timings else None,
        "sample": text[:200],
    }


def bench(base: str, key: str, model: str) -> dict:
    watch = Watch()
    res = {"pp": [], "tg": []}
    try:
        chat(base, key, model, "Hola", 8)  # calentar
        watch.cut()
        for n in (5000, 20000):
            msg = f"[{random.random()}] " + PARA * (n // 60) + "\nResume lo anterior en una frase."
            row = chat(base, key, model, msg, 32)
            row["equipo"] = watch.cut()
            res["pp"].append(row)
            log("  lectura", row["prompt_tokens"], "tokens →", row["pp_tps"], "t/s")
        for p in GEN:
            row = chat(base, key, model, p, 400)
            row["equipo"] = watch.cut()
            res["tg"].append(row)
            log("  escritura", row["completion_tokens"], "tokens →", row["tg_tps"], "t/s")
    finally:
        watch.done.set()
    tg = [r["tg_tps"] for r in res["tg"] if r["tg_tps"]]
    res["tg_mean"] = round(sum(tg) / len(tg), 1) if tg else None
    return res


# --- oCabra ---------------------------------------------------------------------


def model_path(name: str = MODEL) -> str:
    return f"/ocabra/models/{quote(name)}"


def profile() -> dict:
    ps = get(model_path() + "/profiles")
    if not isinstance(ps, list) or not ps:
        raise RuntimeError(f"el modelo no tiene perfil: {str(ps)[:200]}")
    return next((p for p in ps if p.get("is_default")), ps[0])


def must(code: int, d, what: str):
    if not 200 <= code < 300:
        raise RuntimeError(f"{what}: {code} {str(d)[:300]}")
    return d


def set_spec(spec) -> None:
    must(*req("PATCH", model_path(), {"extra_config": {"llama_cpp": {"speculative": spec}}}), "especulación")


def auto_setup() -> dict:
    d = must(*req("POST", model_path() + "/auto-setup", {"gpus": [0], "cpu": True, "apply": True}, 300), "auto-setup")
    return {"rungs": [(r["key"], r["context"], r["placement"]) for r in d.get("rungs", [])],
            "warnings": d.get("warnings")}


def patch_preset(key: str, patch: dict) -> None:
    must(*req("PATCH", f"/ocabra/profiles/{profile()['profile_id']}/runtime-presets/{key}", patch), f"preset {key}")


def unload_all() -> None:
    for m in (MODEL, RS_MODEL):
        req("POST", model_path(m) + "/unload")


def main_preset() -> dict:
    ps = profile().get("runtime_presets") or []
    if not ps:
        raise RuntimeError("el auto-setup no dejó ningún preset")
    return next((p for p in ps if p.get("is_default")), ps[0])


def prepare_llama(exp: dict, rec: dict) -> None:
    set_spec(exp.get("spec"))
    rec["auto_setup"] = auto_setup()
    if exp.get("fixed"):
        d = must(*req("POST", model_path() + "/auto-placement",
                      {"gpus": [0], "cpu": True, "context": exp["fixed"], "slots": 1, "kv": "q8"}, 300), "reparto")
        rec["auto_placement"] = d
        if not d.get("fits"):
            raise RuntimeError(f"no cabe con {exp['fixed']} de contexto: {str(d)[:200]}")
        old = {k: v for k, v in (main_preset().get("placement") or {}).items() if v is not None}
        new = {k: v for k, v in (d.get("placement") or {}).items() if v is not None}
        # Los demás peldaños se apagan: si no, oCabra podría elegir otro al cargar.
        key = main_preset()["preset_key"]
        for p in profile()["runtime_presets"]:
            if p["preset_key"] != key and p.get("enabled", True):
                patch_preset(p["preset_key"], {"enabled": False})
        patch_preset(key, {"context_mode": "fixed", "context_tokens": exp["fixed"], "parallelism": 1,
                           "kv_cache_dtype": "q8", "placement": {**old, **new}})
    if exp.get("place"):
        p = main_preset()
        old = {k: v for k, v in (p.get("placement") or {}).items() if v is not None}
        patch_preset(p["preset_key"], {"placement": {**old, **exp["place"]}})
    rec["preset"] = {k: main_preset().get(k) for k in (
        "preset_key", "context_tokens", "parallelism", "kv_cache_dtype", "placement")}


def prepare_rs(exp: dict, rec: dict) -> None:
    sec = (get(model_path()).get("extra_config") or {}).get("llama_cpp") or {}
    if not sec.get("model_path"):
        raise RuntimeError("no sé dónde está el GGUF del modelo")
    opts = {"model_path": sec["model_path"], "kv_cache_type": "q8", "mtp": None, "vram_budget_mb": None, **exp["rs"]}
    # Sin tope el motor usa toda la VRAM libre y oCabra exige 6 GB para arrancarlo.
    # Con menos libre (512 MB los reserva oCabra), se le pone el tope que quepa.
    free = ((get("/ocabra/diagnostics/gpu").get("gpus") or [{}])[0]).get("free_vram_mb") or 0
    rec["vram_free_mb"] = free
    if 0 < free < 6144 + 600:
        opts["vram_budget_mb"] = free - 800
    body = {"model_id": RS_MODEL, "backend_type": "rustingstrata", "preferred_gpu": 0,
            "display_name": "RustingStrata (batería)", "extra_config": {"rustingstrata": opts}}
    # El alta de un modelo que ya existe responde bien pero no cambia nada: por eso el PATCH va siempre.
    req("POST", "/ocabra/models", body)
    d = must(*req("PATCH", model_path(RS_MODEL), {"extra_config": {"rustingstrata": opts}}), "modelo rustingstrata")
    rec["options"] = (d.get("extra_config") or {}).get("rustingstrata")


def load(name: str, rec: dict) -> dict:
    """Carga el modelo. Si a llama.cpp le falta un poco de VRAM (el escritorio también
    gasta), encoge la caché de expertos (o el lote) lo justo y reintenta; queda en ``ajustes``."""
    for attempt in range(5):
        t0 = time.time()
        code, d = req("POST", model_path(name) + "/load", timeout=600)
        ok = code == 200 and d.get("status") == "loaded"
        error = None if ok else str(d.get("error_message") or d.get("detail") or d)[:1500]
        rec["load"] = {"code": code, "s": round(time.time() - t0), "vram_mb": d.get("vram_used_mb"), "error": error}
        log("  carga", rec["load"])
        if ok:
            return d
        if name == RS_MODEL or "VRAM" not in error and "available after eviction" not in error or attempt == 4:
            break
        p = main_preset()
        place = {k: v for k, v in (p.get("placement") or {}).items() if v is not None}
        m = re.search(r"need (\d+) MB, only (\d+) MB", error)
        lack = int(m[1]) - int(m[2]) + 64 if m else 256
        cache, ubatch = int(place.get("moe_cache_mib") or 0), int(place.get("ubatch_size") or 512)
        if cache:
            place["moe_cache_mib"] = max(0, (cache - lack) // 128 * 128)
            note = f"moe_cache_mib {cache}→{place['moe_cache_mib']}"
        elif ubatch > 512:
            place["ubatch_size"] = ubatch // 2
            note = f"ubatch {ubatch}→{ubatch // 2}"
        else:
            break
        rec.setdefault("ajustes", []).append(note)
        log("  falta VRAM: pruebo con", rec["ajustes"][-1])
        patch_preset(p["preset_key"], {"placement": place})
    raise RuntimeError("no cargó: " + error[:300])


def save_worker_log(label: str, since: float) -> str | None:
    logs = get("/ocabra/diagnostics/worker-logs")
    logs = [x for x in logs if x.get("modified", 0) >= since] if isinstance(logs, list) else []
    if not logs:
        return None
    last = max(logs, key=lambda x: x["modified"])
    code, text = req("GET", f"/ocabra/diagnostics/worker-logs/{urllib.parse.quote(last['name'])}", raw=True)
    if code != 200:
        return None
    (OUT / "logs").mkdir(exist_ok=True)
    (OUT / "logs" / f"{label}.log").write_text(text)
    return f"logs/{label}.log"


def experiment(exp: dict) -> dict:
    label, name = exp["label"], RS_MODEL if exp["engine"] == "rs" else MODEL
    log("=====", label)
    rec = {"label": label, "engine": exp["engine"], "exp": exp, "t": time.time()}
    try:
        unload_all()
        (prepare_rs if exp["engine"] == "rs" else prepare_llama)(exp, rec)
        load(name, rec)
        rec["bench"] = bench(URL + "/v1", api_key(), name)
    except Exception as exc:  # noqa: BLE001 — una prueba rota no para la batería
        rec["error"] = f"{type(exc).__name__}: {exc}"
        log("  ERROR", rec["error"])
    try:
        rec["log"] = save_worker_log(label, rec["t"])
    except Exception:  # noqa: BLE001
        rec["log"] = None
    unload_all()
    rec["dur_s"] = round(time.time() - rec["t"])
    save(rec)
    return rec


# --- Resultados -----------------------------------------------------------------


def save(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.jsonl").open("a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    write_summary()


def records() -> list[dict]:
    f = OUT / "results.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []


def write_summary() -> None:
    rows = ["| Prueba | Carga | Lectura 5k | Lectura 20k | Escritura (media) | MTP aceptado | VRAM máx | GPU | CPU | Temp | Error o ajuste |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in records():
        if "label" not in r:
            continue
        b = r.get("bench") or {}
        pp = [x.get("pp_tps") for x in b.get("pp") or []] + [None, None]
        tg = b.get("tg") or []
        eq = [x.get("equipo") or {} for x in tg]
        dn = sum((x.get("timings") or {}).get("draft_n") or 0 for x in tg)
        da = sum((x.get("timings") or {}).get("draft_n_accepted") or 0 for x in tg)

        def agg(key, what, fn, src=eq):
            v = [e[key][what] for e in src if key in e]
            return round(fn(v)) if v else None

        def mean(v):
            return sum(v) / len(v)

        cells = [r["label"], f"{r['load']['s']} s" if r.get("load") else None, pp[0], pp[1], b.get("tg_mean"),
                 f"{100 * da // dn} %" if dn else None, agg("vram_mb", "max", max), agg("gpu_pct", "media", mean),
                 agg("cpu_pct", "media", mean), agg("temp_c", "max", max),
                 (r.get("error") or ", ".join(r.get("ajustes") or [])).replace("|", "/").replace("\n", " ")[:120]]
        rows.append("| " + " | ".join("—" if c in (None, "") else str(c) for c in cells) + " |")
    (OUT / "resumen.md").write_text(
        "# Resultados\n\nVelocidades en tokens/s medidas desde el cliente. GPU y CPU: uso medio al escribir.\n\n"
        + "\n".join(rows) + "\n")


def state(**kw) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "state.json"
    cur = json.loads(f.read_text()) if f.is_file() else {}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({**cur, **kw, "t": time.time()}, ensure_ascii=False))
    tmp.replace(f)


# --- Comprobar, preparar y restaurar ----------------------------------------------


def update_plan(have) -> tuple[list[str], list[str]]:
    """Qué se actualizará o instalará, y avisos si oCabra no puede actualizarse solo."""
    plan, warn = [], []
    if at_least(have, WANT_VERSION):
        plan.append(f"oCabra: ya está en {have}")
    else:
        plan.append(f"oCabra: {have} → {WANT_VERSION} (se reinicia solo)")
        dep = get("/ocabra/system/update").get("deployment") or {}
        if not dep.get("can_apply"):
            plan[-1] = f"oCabra: está en {have} y no puede actualizarse solo"
            warn.append(f"actualiza oCabra a mano a la {WANT_VERSION} (README, «Qué se actualiza»): "
                        + str(dep.get("reason") or "no dice por qué"))
    b = llama_build()
    now = f"{b.get('version')} {b.get('gpuRuntime')}" if b else "sin instalar"
    if not FLAVOR or (b.get("gpuRuntime") == FLAVOR and str(b.get("version") or "").startswith(LLAMA_VERSION)):
        plan.append(f"llama.cpp ({BACKEND}): se queda en {now}")
    else:
        plan.append(f"llama.cpp ({BACKEND}): {now} → {LLAMA_VERSION} {FLAVOR}")
    rs = backend_row("rustingstrata").get("install_status")
    plan.append("RustingStrata: ya instalado" if rs == "installed" else "RustingStrata: se instalará")
    return plan, warn


def check() -> bool:
    """Todo lo que tiene que cumplirse antes de empezar. No cambia nada."""
    bad, warn = [], []
    code, h = req("GET", "/health")
    if code != 200:
        print(f"MAL    oCabra no responde en {URL}: {h}\n       ¿Está levantado? ¿Otro puerto? (OCABRA_URL)")
        return False
    print("bien   oCabra", h.get("version"), "en", URL)
    if not api_key():
        print("MAL    falta la API key: variable OCABRA_API_KEY o fichero ocabra_key en esta carpeta")
        return False
    code, diag = req("GET", "/ocabra/diagnostics/gpu")
    if code in (401, 403):
        print(f"MAL    la API key no vale ({code}): tiene que ser de un administrador del sistema y sin límites")
        return False
    gpus = diag.get("gpus") or []
    for g in gpus:
        print(f"bien   GPU {g['name']}: {g['used_vram_mb']} de {g['total_vram_mb']} MB usados")
    models = get("/ocabra/models")
    own = [m["model_id"] for m in models if m["model_id"] in (MODEL, RS_MODEL) and m["status"] in ("loaded", "loading")]
    if not gpus:
        bad.append("oCabra no ve ninguna GPU")
    elif own:
        warn.append("la batería descargará antes de empezar: " + ", ".join(own))
    elif gpus[0]["used_vram_mb"] > 1500:
        bad.append(f"la GPU tiene {gpus[0]['used_vram_mb']} MB ocupados: cierra lo que la use")
    elif gpus[0]["used_vram_mb"] > 700:
        warn.append(f"la GPU tiene {gpus[0]['used_vram_mb']} MB ocupados: cuanto menos, mejor")
    warn += [f"oCabra avisa: {p}" for p in diag.get("problems") or []]
    if MODEL not in [m["model_id"] for m in models]:
        bad.append(f"no está el modelo {MODEL}. Los que hay (se elige con MODEL=…): "
                   + ", ".join(m["model_id"] for m in models if m["model_id"].startswith("llama")))
    loaded = [m["model_id"] for m in models
              if m["status"] in ("loaded", "loading") and m["model_id"] not in (MODEL, RS_MODEL) and m.get("current_gpu")]
    if loaded:
        bad.append("hay otros modelos cargados en la GPU, descárgalos en el panel: " + ", ".join(loaded))
    free = shutil.disk_usage(HERE).free / 10**9
    if free < 5:
        bad.append(f"solo quedan {free:.1f} GB libres (hacen falta 5)")
    plan, warn_up = update_plan(h.get("version"))
    warn += warn_up
    print("\nQué hará «start» con las versiones:")
    for line in plan:
        print("   -", line)
    print()
    for w in warn:
        print("aviso ", w)
    for b in bad:
        print("MAL   ", b)
    print("\nTODO LISTO: puedes lanzar «start»" if not bad else "\nNO está listo: arregla lo marcado como MAL")
    return not bad


def ensure_version() -> str | None:
    have = get("/health").get("version")
    if at_least(have, WANT_VERSION):
        return have
    log("actualizando oCabra", have, "→", WANT_VERSION)
    req("POST", "/ocabra/system/update/check")
    code, d = req("POST", "/ocabra/system/update/apply", {"version": WANT_VERSION, "force": True})
    if code >= 300 or code == 0:
        log("  no se puede actualizar solo:", str(d)[:300])
    else:
        for _ in range(48):  # hasta 8 min; el api se reinicia por el camino
            time.sleep(10)
            v = get("/health").get("version")
            if at_least(v, WANT_VERSION):
                time.sleep(15)
                log("  oCabra en", v)
                return v
        have = get("/health").get("version")
    if not at_least(have, MIN_VERSION):
        raise RuntimeError(f"oCabra está en {have} y hace falta {MIN_VERSION} o más: actualízalo desde el panel")
    return have


def backend_row(name: str) -> dict:
    return get(f"/ocabra/backends/{name}")


def wait_install(name: str, minutes: int) -> bool:
    for _ in range(minutes * 6):
        time.sleep(10)
        st = backend_row(name).get("install_status")
        if st and st != "installing":
            log(" ", name, st)
            return st == "installed"
    return False


def llama_build() -> dict:
    for b in get("/ocabra/diagnostics/gpu").get("llamaBuilds") or []:
        if b.get("backend") == BACKEND:
            return {k: b.get(k) for k in ("version", "gpuRuntime", "mesa", "rocm")}
    return {}


def ensure_llama(flavor: str) -> bool:
    if not flavor:
        return True

    def ready() -> bool:
        b = llama_build()
        return b.get("gpuRuntime") == flavor and str(b.get("version") or "").startswith(LLAMA_VERSION)

    if ready():
        return True
    log("instalando llama.cpp", flavor)
    code, d = req("POST", f"/ocabra/backends/{BACKEND}/install", {"method": "oci", "flavor": flavor})
    if not 200 <= code < 300:
        log("  no se pudo:", code, str(d)[:300])
        return False
    return wait_install(BACKEND, 20) and ready()


def ensure_rs() -> bool:
    if backend_row("rustingstrata").get("install_status") == "installed":
        return True
    log("instalando rustingstrata")
    code, d = req("POST", "/ocabra/backends/rustingstrata/install", {"method": "source"})
    if not 200 <= code < 300:
        log("  no se pudo:", code, str(d)[:300])
        return False
    return wait_install("rustingstrata", 10)


SNAP = OUT / "antes.json"


def snapshot() -> None:
    """Cómo estaba el modelo. No se pisa: si la batería se cortó, vale la primera foto."""
    if SNAP.is_file():
        return
    m = get(model_path())
    SNAP.write_text(json.dumps({
        "speculative": ((m.get("extra_config") or {}).get("llama_cpp") or {}).get("speculative"),
        "presets": profile().get("runtime_presets") or [], "build": llama_build()}, ensure_ascii=False))


def restore() -> bool:
    unload_all()
    if not SNAP.is_file():
        log("no hay nada que restaurar")
        return True
    snap, problems = json.loads(SNAP.read_text()), []
    try:
        old = snap["build"].get("gpuRuntime")
        if old and llama_build().get("gpuRuntime") != old and not ensure_llama(old):
            problems.append(f"llama.cpp no volvió a {old}")
        set_spec(snap["speculative"])
        auto_setup()
        now = {p["preset_key"] for p in profile()["runtime_presets"]}
        for p in snap["presets"]:
            if p["preset_key"] not in now:
                problems.append(f"falta el preset {p['preset_key']}")
                continue
            patch_preset(p["preset_key"], {k: p[k] for k in (
                "label", "context_mode", "context_tokens", "parallelism", "kv_cache_dtype",
                "placement_policy", "preferred_gpus", "placement", "enabled", "is_default", "priority",
            ) if p.get(k) is not None})
        extra = now - {p["preset_key"] for p in snap["presets"]}
        if extra and snap["presets"]:
            problems.append(f"presets nuevos del auto-setup: {sorted(extra)}")
    except Exception as exc:  # noqa: BLE001
        problems.append(str(exc))
    for p in problems:
        log("  ATENCIÓN al restaurar:", p)
    if not problems:
        SNAP.rename(SNAP.with_name("antes-restaurado.json"))
        log("nodo restaurado")
    save({"restore": problems or "ok", "t": time.time()})
    return not problems


# --- Ejecución --------------------------------------------------------------------


def run(extra: bool) -> int:
    def on_term(*_):
        raise Stop

    signal.signal(signal.SIGTERM, on_term)
    plan = EXTRA if extra else PLAN
    if os.environ.get("ONLY"):
        plan = [e for e in PLAN + EXTRA if e["label"] in os.environ["ONLY"].split(",")]
    deadline = time.time() + (75 if extra else BUDGET_MIN) * 60
    done = {r["label"] for r in records() if r.get("label") and not r.get("error")}
    failed = None
    state(status="en marcha", pid=os.getpid(), started=time.time(), step="preparando", total=len(plan), error=None)
    try:
        version = ensure_version()
        snapshot()
        if not ensure_llama(FLAVOR):
            log("sigo con la build de llama.cpp que hay:", llama_build())
        rs_ok = ensure_rs()
        save({"start": {"version": version, "build": llama_build(), "rustingstrata": backend_row("rustingstrata"),
                        "model": MODEL, "system": system_info(), "gpu": get("/ocabra/diagnostics/gpu")}, "t": time.time()})
        longest = KEEP_FREE_MIN * 60
        for i, exp in enumerate(plan, 1):
            if exp["label"] in done:
                log("ya medida:", exp["label"])
                continue
            if time.time() + longest > deadline:
                log("no da tiempo a más pruebas; quedan:", ", ".join(e["label"] for e in plan[i - 1:]))
                break
            if exp["engine"] == "rs" and not rs_ok:
                save({"label": exp["label"], "engine": "rs", "error": "rustingstrata no se pudo instalar"})
                continue
            if exp["engine"] == "llama" and exp.get("flavor") and not ensure_llama(exp["flavor"]):
                save({"label": exp["label"], "engine": "llama", "error": f"no se pudo instalar {exp['flavor']}"})
                continue
            state(step=f"{i}/{len(plan)} {exp['label']}")
            longest = max(longest, experiment(exp)["dur_s"])
        else:
            # Si sobra tiempo, se repite la mejor de cada motor: dice cuánto varía la medida.
            for engine in ("llama", "rs"):
                ok = [r for r in records() if r.get("engine") == engine and not r.get("error")
                      and (r.get("bench") or {}).get("tg_mean") and r["exp"] in plan]
                if ok and not extra and time.time() + longest < deadline:
                    best = max(ok, key=lambda r: r["bench"]["tg_mean"])["exp"]
                    state(step=f"repetición de {best['label']}")
                    experiment({**best, "label": best["label"] + "-repetida"})
    except Stop:
        failed = "parada a petición"
    except Exception as exc:  # noqa: BLE001
        failed = f"{type(exc).__name__}: {exc}"
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # restaurar no se interrumpe
    if failed:
        log("PARADA:", failed)
    state(step="restaurando")
    ok = restore()
    write_summary()
    state(status="error" if failed or not ok else "terminada", step="fin", pid=None,
          error=failed or (None if ok else "no se restauró todo: mira run.log"))
    log("FIN")
    return 1 if failed or not ok else 0


def running_pid() -> int | None:
    f = OUT / "state.json"
    pid = json.loads(f.read_text()).get("pid") if f.is_file() else None
    # El número puede haberse reutilizado: solo vale si es este mismo script.
    return pid if pid and "bateria.py" in (_read(f"/proc/{pid}/cmdline") or "") else None


def status() -> int:
    f = OUT / "state.json"
    if not f.is_file():
        print("no se ha lanzado")
        return 1
    st, pid = json.loads(f.read_text()), running_pid()
    mins = round((time.time() - st.get("started", time.time())) / 60)
    if st["status"] == "en marcha" and not pid:
        print("CORTADA a medias: ejecuta «restore» y después «start» (sigue por donde iba)")
        return 1
    print(f"{st['status']} · {st.get('step')} · {mins} min desde el inicio" + (f" · {st['error']}" if st.get("error") else ""))
    print("\n".join((_read(OUT / "run.log") or "").splitlines()[-12:]))
    if st["status"] != "en marcha":
        print("\n" + (_read(OUT / "resumen.md") or ""))
    return 2 if st["status"] == "en marcha" else 0 if st["status"] == "terminada" else 1


def main() -> int:
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else "help"), sys.argv[2:]
    if cmd == "check":
        return 0 if check() else 1
    if cmd in ("start", "restore", "external") and running_pid():
        print("la batería ya está en marcha: mira «status»")
        return 1
    if cmd == "start":
        if not check():
            return 1
        OUT.mkdir(parents=True, exist_ok=True)
        state(status="en marcha", step="arrancando", started=time.time(), pid=None, error=None)
        with (OUT / "run.log").open("a") as fh:
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_run", *args], stdout=fh,
                                 stderr=fh, stdin=subprocess.DEVNULL, start_new_session=True)
        state(pid=p.pid)
        print("\nEn marcha en segundo plano. Consulta «python3 bateria.py status» cada pocos minutos.")
        return 0
    if cmd == "_run":
        return run("--extra" in args)
    if cmd == "status":
        return status()
    if cmd == "stop":
        pid = running_pid()
        if not pid:
            print("no está en marcha")
            return 0
        os.kill(pid, signal.SIGTERM)
        print("parando y restaurando; confírmalo con «status» en un par de minutos")
        return 0
    if cmd == "restore":
        return 0 if restore() else 1
    if cmd == "external" and len(args) == 3:
        base, name, label = args[0].rstrip("/"), args[1], args[2]
        rec = {"label": label, "engine": "externo", "t": time.time(), "url": base, "model": name}
        try:
            rec["bench"] = bench(base, os.environ.get("EXTERNAL_API_KEY", ""), name)
        except Exception as exc:  # noqa: BLE001
            rec["error"] = f"{type(exc).__name__}: {exc}"
            log("ERROR", rec["error"])
        save(rec)
        return 1 if rec.get("error") else 0
    if cmd == "pack":
        dest = HERE / f"resultados-ocabra-{time.strftime('%Y%m%d-%H%M')}.tar.gz"
        write_summary()
        with tarfile.open(dest, "w:gz") as tar:
            tar.add(OUT, arcname="resultados")
        print(dest)
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
