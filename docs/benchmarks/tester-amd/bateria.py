#!/usr/bin/env python3
"""Batería de oCabra para el PC del tester. Un solo fichero, solo biblioteca estándar.

    python3 bateria.py check   [--casos F]   comprueba que todo está listo (no cambia nada)
    python3 bateria.py start   [--casos F]   lanza la batería en segundo plano y vuelve enseguida
    python3 bateria.py status                por dónde va (código 0 terminada, 2 en marcha, 1 error)
    python3 bateria.py stop                  la para y deja el nodo como estaba
    python3 bateria.py restore               solo dejar el nodo como estaba
    python3 bateria.py external URL MODELO ETIQUETA   mide otro servidor compatible con OpenAI
    python3 bateria.py pack                  junta los resultados en un .tar.gz

Sin ``--casos`` hace la primera tanda (``PLAN``). Con ``--casos tanda2.json`` hace
los casos de ese fichero y guarda en ``resultados-tanda2/``; ``status``, ``stop``,
``restore`` y ``pack`` siguen con la última tanda lanzada (``actual.json``).

La API key de oCabra (rol administrador del sistema) se lee de OCABRA_API_KEY o,
si no está, del fichero ``ocabra_key`` de esta carpeta; nunca se imprime ni se
guarda en los resultados (se tapa con *** en todo lo que se escribe). Otras
variables: OCABRA_URL (http://127.0.0.1:8484), MODEL, SMALL_MODEL.

El script nunca hace DELETE: en oCabra borrar un modelo borra sus ficheros.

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
URL = os.environ.get("OCABRA_URL", "http://127.0.0.1:8484").rstrip("/")
MODEL = os.environ.get("MODEL", "llamacpp_mks/qwen4-35b-a3b-gsq-rco-q3_k_xl")
RS_MODEL = "rustingstrata/tester-bench"
BACKEND = MODEL.split("/", 1)[0]
WANT_VERSION, MIN_VERSION = "0.218.2", "0.217.2"
LLAMA_VERSION = os.environ.get("LLAMA_VERSION", "e1cc7c594")
FLAVOR = os.environ.get("FLAVOR", "vulkan")
BUDGET_MIN = float(os.environ.get("BUDGET_MIN", "42"))
KEEP_FREE_MIN = 6  # no empieza una prueba con menos de esto por delante
POLL_S = float(os.environ.get("POLL_S", "10"))  # espera entre sondeos (instalar, actualizar, recuperarse)
SYSFS = os.environ.get("BATERIA_SYSFS", "/sys")  # los tests apuntan a un sysfs falso
SMALL_MAX_GB = float(os.environ.get("SMALL_MAX_GB", "5.5"))  # «cabe entero» en 8 GB con su KV
POINTER = HERE / "actual.json"  # qué tanda es la actual, para status/stop/restore/pack

OUT = Path(os.environ.get("RESULTS_DIR", HERE / "resultados"))
SNAP = OUT / "antes.json"


def set_out(path: Path) -> None:
    global OUT, SNAP
    OUT, SNAP = Path(path), Path(path) / "antes.json"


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
SMALL = "$PEQUENO"  # en un fichero de casos: el modelo pequeño que cabe entero en la GPU


class Stop(BaseException):
    """La batería se para (SIGTERM, SIGINT, SIGHUP)."""


class CaseTimeout(Exception):
    """Un caso pasó de su tope de tiempo (SIGALRM)."""


# --- La clave no sale nunca --------------------------------------------------------


def api_key() -> str:
    key = os.environ.get("OCABRA_API_KEY", "").strip()
    file = HERE / "ocabra_key"
    if not key and file.is_file():
        key = file.read_text().strip()
    return key


_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=\-]{8,}")


def redact(text) -> str:
    text = str(text)
    for secret in (api_key(), os.environ.get("EXTERNAL_API_KEY", "").strip()):
        if len(secret) >= 6:
            text = text.replace(secret, "***")
    return _BEARER.sub(r"\1***", text)


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), redact(" ".join(map(str, a))), flush=True)


def say(*a) -> None:
    print(redact(" ".join(map(str, a))), flush=True)


def at_least(have, want: str) -> bool:
    try:
        return tuple(map(int, str(have).split("."))) >= tuple(map(int, want.split(".")))
    except ValueError:
        return False


# --- HTTP -------------------------------------------------------------------


def req(method: str, path: str, body=None, timeout: float = 120, raw: bool = False):
    """``(código, respuesta)``; código 0 si no hay conexión."""
    if method.upper() == "DELETE":
        # DELETE /ocabra/models/... borra los ficheros del modelo. La batería no lo necesita nunca.
        raise RuntimeError(f"la batería no hace DELETE ({path})")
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
    cards = [c for c in glob.glob(SYSFS + "/class/drm/card[0-9]*/device") if _read(c + "/vendor") == "0x1002"]
    return max(cards, key=lambda c: int(_read(c + "/mem_info_vram_total") or 0), default=None)


def _cpu_times() -> tuple[int, int]:
    v = [int(x) for x in (_read("/proc/stat") or "cpu 0").splitlines()[0].split()[1:9]]
    return sum(v), sum(v) - sum(v[3:5])


def _dpm(card: str, name: str) -> str | None:
    cur = [x for x in (_read(f"{card}/{name}") or "").splitlines() if x.endswith("*")]
    return cur[0].split(":", 1)[1].strip(" *") if cur else None


def _meminfo() -> dict:
    out = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, _, v = line.partition(":")
        if v.strip().split()[:1] and v.split()[0].isdigit():
            out[k] = int(v.split()[0]) // 1024
    return out


class Watch:
    """Muestrea GPU, CPU y RAM cada ``every`` s; ``cut()`` resume desde la última vez.
    Con ``series`` guarda además la evolución (para ver cómo sube el GTT al cargar)."""

    def __init__(self, every: float = 1.0, series: bool = False) -> None:
        self.card, self.rows, self.last = amd_card(), [], _cpu_times()
        self.hwmon = next(iter(glob.glob((self.card or "/nada") + "/hwmon/hwmon*")), "/nada")
        self.every, self.series, self.t0, self.trace = every, series, time.time(), []
        self.done = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while not self.done.wait(self.every):
            total, busy = _cpu_times()
            row = {"cpu_pct": round(100 * (busy - self.last[1]) / max(1, total - self.last[0]), 1)}
            self.last = (total, busy)
            mem = _meminfo()
            row["ram_free_mb"] = mem.get("MemAvailable")
            row["mlocked_mb"] = mem.get("Mlocked")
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
            if self.series and len(self.trace) < 2400:
                self.trace.append([round(time.time() - self.t0, 2), row.get("vram_mb"), row.get("gtt_mb"),
                                   row.get("ram_free_mb"), row.get("mlocked_mb")])

    def cut(self) -> dict:
        rows, self.rows = self.rows, []
        out = {}
        for k in ("gpu_pct", "cpu_pct", "vram_mb", "gtt_mb", "temp_c", "watts", "ram_free_mb", "mlocked_mb"):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                out[k] = {"media": round(sum(v) / len(v), 1), "max": max(v), "min": min(v)}
        for k in ("sclk", "mclk", "pcie"):
            v = [r[k] for r in rows if r.get(k)]
            if v:
                out[k] = max(set(v), key=v.count)
        return out

    def stop(self) -> None:
        self.done.set()


def mem_snapshot() -> dict:
    """VRAM, GTT y RAM ahora, más los límites del kernel que deciden cuánto GTT hay."""
    out: dict = {}
    card = amd_card()
    if card:
        for name in ("vram_total", "vram_used", "vis_vram_total", "vis_vram_used", "gtt_total", "gtt_used"):
            v = _read(f"{card}/mem_info_{name}")
            if v and v.isdigit():
                out[name + "_mb"] = int(v) >> 20
    mem = _meminfo()
    for k in ("MemTotal", "MemAvailable", "MemFree", "Mlocked", "Unevictable", "Shmem", "Cached", "SwapFree"):
        if k in mem:
            out[k] = mem[k]
    params = {
        "amdgpu.gttsize": SYSFS + "/module/amdgpu/parameters/gttsize",
        "amdgpu.no_system_mem_limit": SYSFS + "/module/amdgpu/parameters/no_system_mem_limit",
        "ttm.pages_limit": SYSFS + "/module/ttm/parameters/pages_limit",
        "ttm.dma32_pages_limit": SYSFS + "/module/ttm/parameters/dma32_pages_limit",
    }
    for k, path in params.items():
        v = _read(path)
        if v is not None:
            out[k] = v
    if str(out.get("ttm.pages_limit", "")).isdigit():
        out["ttm_pages_limit_mb"] = int(out["ttm.pages_limit"]) * 4096 >> 20
    return out


KERNEL_RE = re.compile(r"amdgpu|drm|ttm|radv|kfd|gpu|ring|reset|oom|out of memory|killed process|vm_fault|page fault",
                       re.I)


def kernel_lines() -> tuple[str | None, list[str]]:
    """El log del kernel, si se puede leer sin root (dmesg o journalctl)."""
    for cmd in (["dmesg"], ["journalctl", "-k", "-b", "-q", "--no-pager", "-n", "3000"]):
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            continue
        if p.returncode == 0 and p.stdout.strip():
            return cmd[0], p.stdout.splitlines()[-3000:]
    return None, []


def kernel_new(before: list[str]) -> tuple[str | None, list[str], int]:
    """``(fuente, líneas nuevas que hablan de GPU/memoria, cuántas nuevas en total)``."""
    src, after = kernel_lines()
    seen = set(before)
    new = [x for x in after if x not in seen]
    return src, [x for x in new if KERNEL_RE.search(x)][-400:], len(new)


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
    info["memoria"] = mem_snapshot()
    info["kernel_log"] = kernel_lines()[0] or "no se puede leer sin root"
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


#: Qué mide cada modo: lecturas (tokens del prompt) y escrituras (prompts de GEN).
BENCH_MODES = {"completa": ((5000, 20000), GEN), "corta": ((5000,), GEN[:1]), "carga": ((), [])}


def bench(base: str, key: str, model: str, mode: str = "completa") -> dict:
    reads, writes = BENCH_MODES[mode]
    watch = Watch()
    res = {"modo": mode, "pp": [], "tg": []}
    try:
        res["calentar"] = chat(base, key, model, "Hola", 8)  # calentar; en «carga» prueba que responde
        watch.cut()
        for n in reads:
            msg = f"[{random.random()}] " + PARA * (n // 60) + "\nResume lo anterior en una frase."
            row = chat(base, key, model, msg, 32)
            row["equipo"] = watch.cut()
            res["pp"].append(row)
            log("  lectura", row["prompt_tokens"], "tokens →", row["pp_tps"], "t/s")
        for p in writes:
            row = chat(base, key, model, p, 400)
            row["equipo"] = watch.cut()
            res["tg"].append(row)
            log("  escritura", row["completion_tokens"], "tokens →", row["tg_tps"], "t/s")
    finally:
        watch.stop()
    tg = [r["tg_tps"] for r in res["tg"] if r["tg_tps"]]
    res["tg_mean"] = round(sum(tg) / len(tg), 1) if tg else None
    return res


# --- oCabra ---------------------------------------------------------------------


def model_path(name: str = MODEL) -> str:
    return f"/ocabra/models/{quote(name)}"


def profile(name: str = MODEL) -> dict:
    ps = get(model_path(name) + "/profiles")
    if not isinstance(ps, list) or not ps:
        raise RuntimeError(f"el modelo no tiene perfil: {str(ps)[:200]}")
    return next((p for p in ps if p.get("is_default")), ps[0])


def must(code: int, d, what: str):
    if not 200 <= code < 300:
        raise RuntimeError(f"{what}: {code} {str(d)[:300]}")
    return d


def get_spec(name: str = MODEL):
    return ((get(model_path(name)).get("extra_config") or {}).get("llama_cpp") or {}).get("speculative")


def set_spec(spec, name: str = MODEL) -> None:
    must(*req("PATCH", model_path(name), {"extra_config": {"llama_cpp": {"speculative": spec}}}), "especulación")


def auto_setup(name: str = MODEL, apply: bool = True) -> dict:
    d = must(*req("POST", model_path(name) + "/auto-setup", {"gpus": [0], "cpu": True, "apply": apply}, 300),
             "auto-setup")
    return {"rungs": [(r.get("key"), r.get("context"), r.get("placement")) for r in d.get("rungs", [])],
            "warnings": d.get("warnings")}


def patch_preset(key: str, patch: dict, name: str = MODEL) -> None:
    must(*req("PATCH", f"/ocabra/profiles/{profile(name)['profile_id']}/runtime-presets/{key}", patch),
         f"preset {key}")


def main_preset(name: str = MODEL) -> dict:
    ps = profile(name).get("runtime_presets") or []
    if not ps:
        raise RuntimeError("el auto-setup no dejó ningún preset")
    return next((p for p in ps if p.get("is_default")), ps[0])


def preset_view(name: str = MODEL) -> dict:
    p = main_preset(name)
    return {k: p.get(k) for k in ("preset_key", "context_tokens", "parallelism", "kv_cache_dtype", "placement")}


TOUCHED = [MODEL, RS_MODEL]  # modelos que la batería carga; se descargan entre casos


def unload_all() -> None:
    for m in TOUCHED:
        req("POST", model_path(m) + "/unload")


def solo_default(name: str) -> str:
    """Apaga los peldaños que no son el principal (si no, oCabra podría elegir otro al cargar)."""
    key = main_preset(name)["preset_key"]
    for p in profile(name)["runtime_presets"]:
        if p["preset_key"] != key and p.get("enabled", True):
            patch_preset(p["preset_key"], {"enabled": False}, name)
    return key


def apply_frozen(name: str, preset: dict) -> None:
    """Pone en el preset principal exactamente ``preset`` (contexto, huecos, KV y reparto)."""
    key = solo_default(name)
    patch = {"context_mode": "fixed", **{k: v for k, v in preset.items() if k != "placement"}}
    patch["placement"] = dict(preset.get("placement") or {})
    patch_preset(key, patch, name)


def prepare_llama(exp: dict, rec: dict, name: str = MODEL) -> None:
    if exp.get("preset") == "tal_cual":  # no se toca nada del modelo
        rec["preset"] = preset_view(name)
        return
    set_spec(exp.get("spec"), name)
    if isinstance(exp.get("preset"), dict):
        apply_frozen(name, exp["preset"])
    else:
        rec["auto_setup"] = auto_setup(name)
    if exp.get("fixed"):
        d = must(*req("POST", model_path(name) + "/auto-placement",
                      {"gpus": [0], "cpu": True, "context": exp["fixed"], "slots": 1, "kv": "q8"}, 300), "reparto")
        rec["auto_placement"] = d
        if not d.get("fits"):
            raise RuntimeError(f"no cabe con {exp['fixed']} de contexto: {str(d)[:200]}")
        old = {k: v for k, v in (main_preset(name).get("placement") or {}).items() if v is not None}
        new = {k: v for k, v in (d.get("placement") or {}).items() if v is not None}
        key = solo_default(name)
        patch_preset(key, {"context_mode": "fixed", "context_tokens": exp["fixed"], "parallelism": 1,
                           "kv_cache_dtype": "q8", "placement": {**old, **new}}, name)
    if exp.get("place"):
        p = main_preset(name)
        patch_preset(p["preset_key"], {"placement": {**(p.get("placement") or {}), **exp["place"]}}, name)
    rec["preset"] = preset_view(name)


def prepare_rs(exp: dict, rec: dict, name: str = RS_MODEL) -> None:
    sec = (get(model_path()).get("extra_config") or {}).get("llama_cpp") or {}
    if not sec.get("model_path"):
        raise RuntimeError("no sé dónde está el GGUF del modelo")
    opts = {"model_path": sec["model_path"], "kv_cache_type": "q8", "mtp": None, "vram_budget_mb": None, **exp["rs"]}
    # Sin tope el motor usa toda la VRAM libre y oCabra exige 6 GB para arrancarlo.
    # Con menos libre (512 MB los reserva oCabra), se le pone el tope que quepa.
    free = gpu0().get("free_vram_mb") or 0
    rec["vram_free_mb"] = free
    if 0 < free < 6144 + 600:
        opts["vram_budget_mb"] = free - 800
    body = {"model_id": RS_MODEL, "backend_type": "rustingstrata", "preferred_gpu": 0,
            "display_name": "RustingStrata (batería)", "extra_config": {"rustingstrata": opts}}
    # El alta de un modelo que ya existe responde bien pero no cambia nada: por eso el PATCH va siempre.
    req("POST", "/ocabra/models", body)
    d = must(*req("PATCH", model_path(RS_MODEL), {"extra_config": {"rustingstrata": opts}}), "modelo rustingstrata")
    rec["options"] = (d.get("extra_config") or {}).get("rustingstrata")


def gpu0() -> dict:
    return (get("/ocabra/diagnostics/gpu").get("gpus") or [{}])[0]


def load(name: str, rec: dict, adjust: bool = True) -> dict:
    """Carga el modelo. Si a llama.cpp le falta un poco de VRAM (el escritorio también
    gasta), encoge la caché de expertos (o el lote) lo justo y reintenta; queda en ``ajustes``.
    Con ``adjust`` falso no toca nada: un 409 también es un resultado."""
    error = None
    for attempt in range(5):
        t0 = time.time()
        code, d = req("POST", model_path(name) + "/load", timeout=600)
        ok = code == 200 and d.get("status") == "loaded"
        error = None if ok else str(d.get("error_message") or d.get("detail") or d)[:1500]
        rec["load"] = {"code": code, "s": round(time.time() - t0), "vram_mb": d.get("vram_used_mb"), "error": error}
        log("  carga", rec["load"])
        if ok:
            return d
        if not adjust or name == RS_MODEL or "VRAM" not in error and "available after eviction" not in error \
                or attempt == 4:
            break
        p = main_preset(name)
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
        patch_preset(p["preset_key"], {"placement": place}, name)
    raise RuntimeError("no cargó: " + str(error)[:300])


def save_worker_log(label: str, since: float) -> str | None:
    logs = get("/ocabra/diagnostics/worker-logs")
    logs = [x for x in logs if x.get("modified", 0) >= since] if isinstance(logs, list) else []
    if not logs:
        return None
    last = max(logs, key=lambda x: x["modified"])
    code, text = req("GET", f"/ocabra/diagnostics/worker-logs/{urllib.parse.quote(last['name'])}", raw=True)
    if code != 200:
        return None
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    (OUT / "logs" / f"{label}.log").write_text(redact(text))
    return f"logs/{label}.log"


def wait_recovery(base_used: int | None, max_s: float = 90) -> dict:
    """Tras una carga fallida: cuánto tarda la GPU en volver a estar vacía."""
    t0 = time.time()
    while True:
        g = gpu0()
        used = g.get("used_vram_mb")
        if used is not None and (base_used is None or used <= base_used + 300):
            return {"s": round(time.time() - t0), "used_vram_mb": used, "ok": True}
        if time.time() - t0 > max_s:
            return {"s": round(time.time() - t0), "used_vram_mb": used, "ok": False}
        time.sleep(POLL_S)


def _on_alarm(*_):
    raise CaseTimeout


def arm(seconds: float) -> None:
    signal.signal(signal.SIGALRM, _on_alarm)
    signal.setitimer(signal.ITIMER_REAL, max(1.0, seconds))


def disarm() -> None:
    signal.setitimer(signal.ITIMER_REAL, 0)


def experiment(exp: dict, cap_s: float | None = None, base_used: int | None = None) -> dict:
    engine = exp.get("engine", "llama")
    label, name = exp["label"], RS_MODEL if engine == "rs" else exp.get("model") or MODEL
    log("=====", label)
    rec = {"label": label, "engine": engine, "exp": exp, "model": name, "tarea": exp.get("tarea"), "t": time.time()}
    _, kbefore = kernel_lines()
    loading = None
    try:
        if cap_s:
            arm(cap_s)
        unload_all()
        if exp.get("kind") == "propuesta":
            rec["propuesta"] = auto_setup(name, apply=False)
            rec["antes_carga"] = mem_snapshot()
            log("  propuesta:", json.dumps(rec["propuesta"], ensure_ascii=False)[:600])
        else:
            (prepare_rs if engine == "rs" else prepare_llama)(exp, rec, name)
            if engine != "rs":
                rec["build"] = llama_build(name.split("/", 1)[0])
                rec["llama_cpp"] = {k: v for k, v in ((get(model_path(name)).get("extra_config") or {})
                                                      .get("llama_cpp") or {}).items() if k != "model_path"}
            rec["antes_carga"] = mem_snapshot()
            loading = Watch(every=0.25, series=True)
            try:
                load(name, rec, exp.get("adjust", True))
            finally:
                loading.stop()
                rec["carga_equipo"] = loading.cut()
                rec["carga_serie"] = loading.trace
            if engine != "rs":
                rec["preset_final"] = preset_view(name)
            rec["bench"] = bench(URL + "/v1", api_key(), name, exp.get("bench", "completa"))
    except CaseTimeout:
        rec["error"] = f"CaseTimeout: pasó del tope del caso ({round(cap_s or 0)} s)"
        log("  ERROR", rec["error"])
    except Exception as exc:  # noqa: BLE001 — una prueba rota no para la batería
        rec["error"] = f"{type(exc).__name__}: {exc}"
        log("  ERROR", rec["error"])
    finally:
        disarm()
    rec["despues"] = mem_snapshot()
    src, klines, knew = kernel_new(kbefore)
    rec["kernel"] = {"fuente": src, "nuevas": knew, "gpu_o_memoria": len(klines)}
    if klines:
        (OUT / "logs").mkdir(parents=True, exist_ok=True)
        (OUT / "logs" / f"{label}.kernel.log").write_text(redact("\n".join(klines) + "\n"))
        rec["kernel"]["log"] = f"logs/{label}.kernel.log"
    try:
        rec["log"] = save_worker_log(label, rec["t"])
    except Exception:  # noqa: BLE001
        rec["log"] = None
    unload_all()
    if rec.get("error") and loading is not None:
        rec["gpu_tras_fallo"] = gpu0()
        rec["recuperacion"] = wait_recovery(base_used)
        log("  recuperación de la GPU:", rec["recuperacion"])
    # Completo = no hay que repetirlo al reanudar. Si el caso espera poder fallar
    # (``retry: false``), un fallo de carga también es un resultado.
    rec["completo"] = not rec.get("error") or not exp.get("retry", True)
    rec["dur_s"] = round(time.time() - rec["t"])
    save(rec)
    return rec


# --- Resultados -----------------------------------------------------------------


def save(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "results.jsonl").open("a") as fh:
        fh.write(redact(json.dumps(rec, ensure_ascii=False)) + "\n")
    write_summary()


def records() -> list[dict]:
    f = OUT / "results.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []


def _cell(c) -> str:
    return "—" if c in (None, "") else str(c).replace("|", "/").replace("\n", " ")


def write_summary() -> None:
    recs = records()
    rows = ["| Prueba | Carga | Lectura 5k | Lectura 20k | Escritura (media) | MTP aceptado | VRAM máx | GPU | CPU | Temp | Error o ajuste |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    loads = ["| Prueba | Build | mmap | Contexto × huecos | MTP | Resultado | Carga | VRAM máx | GTT máx / total | RAM libre mín | Mlocked máx | Kernel |",
             "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|"]
    builds = {}
    for r in recs:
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
                 (r.get("error") or ", ".join(r.get("ajustes") or []))[:120]]
        rows.append("| " + " | ".join(_cell(c) for c in cells) + " |")
        bd = r.get("build") or {}
        if bd:
            builds[(bd.get("gpuRuntime"), bd.get("version"))] = bd
        if "carga_equipo" in r and r.get("engine") != "rs":
            p, ce = r.get("preset") or {}, r.get("carga_equipo") or {}
            pl = p.get("placement") or {}
            spec = (r.get("exp") or {}).get("spec") or (r.get("llama_cpp") or {}).get("speculative")
            gtt_total = (r.get("antes_carga") or {}).get("gtt_total_mb")
            res = "carga y responde" if r.get("bench") else ("no carga" if r.get("error") and not r.get("preset_final")
                                                             else "error tras cargar")
            if (r.get("error") or "").startswith("CaseTimeout"):
                res = "tope de tiempo"
            gm = (ce.get("gtt_mb") or {}).get("max")
            k = r.get("kernel") or {}
            loads.append("| " + " | ".join(_cell(c) for c in [
                r["label"], f"{bd.get('gpuRuntime')} {bd.get('version')}" if bd else None,
                {False: "no", True: "sí", None: "por defecto (sí)"}.get(pl.get("mmap"), pl.get("mmap")),
                f"{p.get('context_tokens')} × {p.get('parallelism')}" if p else None,
                f"{spec.get('spec_type')} {spec.get('draft_n')}" if isinstance(spec, dict) else "no",
                res, f"{r['load']['s']} s" if r.get("load") else None,
                (ce.get("vram_mb") or {}).get("max"),
                f"{gm if gm is not None else '—'} / {gtt_total if gtt_total is not None else '—'}",
                (ce.get("ram_free_mb") or {}).get("min"), (ce.get("mlocked_mb") or {}).get("max"),
                f"{k.get('gpu_o_memoria')} líneas" if k.get("fuente") else "sin acceso",
            ]) + " |")
    head = ""
    if builds:
        head = "Builds de llama.cpp usadas: " + "; ".join(
            f"{v.get('gpuRuntime')} {v.get('version')} (Mesa {v.get('mesa') or '—'}, ROCm {v.get('rocm') or '—'})"
            for v in builds.values()) + "\n\n"
    text = ("# Resultados\n\nVelocidades en tokens/s medidas desde el cliente. GPU y CPU: uso medio al escribir.\n\n"
            + head + "\n".join(rows) + "\n")
    if len(loads) > 2:
        text += ("\n## Cargas y memoria\n\nMedido cada 0,25 s mientras carga. GTT total = `mem_info_gtt_total`.\n\n"
                 + "\n".join(loads) + "\n")
    (OUT / "resumen.md").write_text(redact(text))


def state(**kw) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "state.json"
    cur = json.loads(f.read_text()) if f.is_file() else {}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({**cur, **kw, "t": time.time()}, ensure_ascii=False))
    tmp.replace(f)


# --- Fichero de casos ---------------------------------------------------------------


def load_cases(path: str) -> dict:
    """Lee un fichero de casos y resuelve los presets por nombre."""
    f = Path(path)
    if not f.is_absolute() and not f.is_file():
        f = HERE / path
    spec = json.loads(f.read_text())
    # Las claves que empiezan por «_» son notas para quien lee el fichero, no van a la API.
    presets = {k: {f: v for f, v in p.items() if not f.startswith("_")} for k, p in (spec.get("presets") or {}).items()}
    for c in spec["casos"]:
        if isinstance(c.get("preset"), str) and c["preset"] != "tal_cual":
            c["preset"] = json.loads(json.dumps(presets[c["preset"]]))
    spec.setdefault("nombre", f.stem)
    return spec


def resolve_small() -> str | None:
    """El modelo pequeño (entero en GPU) para comparar motores. Se elige una vez y se
    apunta en ``pequeno.txt`` para que una reanudación use el mismo."""
    f = OUT / "pequeno.txt"
    if f.is_file():
        return f.read_text().strip() or None
    choice = os.environ.get("SMALL_MODEL", "").strip()
    if not choice:
        cands = small_candidates()
        choice = cands[0][0] if cands else ""
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(choice)
    return choice or None


def small_candidates() -> list[tuple[str, float]]:
    models = get("/ocabra/models")
    out = []
    for m in models if isinstance(models, list) else []:
        mid, size = m.get("model_id", ""), (m.get("disk_size_bytes") or 0) / 1e9
        if mid.startswith(BACKEND + "/") and mid != MODEL and 0.3 < size <= SMALL_MAX_GB \
                and not re.search(r"embed|rerank|whisper|mmproj|tts|vision-only", mid, re.I):
            out.append((mid, round(size, 2)))
    return sorted(out, key=lambda x: -x[1])


# --- Comprobar, preparar y restaurar ----------------------------------------------


def update_plan(have, flavors: list[str]) -> tuple[list[str], list[str]]:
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
    for fl in flavors:
        if b.get("gpuRuntime") == fl and str(b.get("version") or "").startswith(LLAMA_VERSION):
            plan.append(f"llama.cpp ({BACKEND}): {fl} ya instalado ({now})")
        else:
            plan.append(f"llama.cpp ({BACKEND}): {now} → {LLAMA_VERSION} {fl}")
    if b:
        plan.append(f"llama.cpp ({BACKEND}): al acabar vuelve a {now}")
    return plan, warn


def check(cases: dict | None = None) -> bool:
    """Todo lo que tiene que cumplirse antes de empezar. No cambia nada."""
    bad, warn = [], []
    code, h = req("GET", "/health")
    if code != 200:
        say(f"MAL    oCabra no responde en {URL}: {h}\n       ¿Está levantado? ¿Otro puerto? (OCABRA_URL)")
        return False
    say("bien   oCabra", h.get("version"), "en", URL)
    if not api_key():
        say("MAL    falta la API key: variable OCABRA_API_KEY o fichero ocabra_key en esta carpeta")
        return False
    code, diag = req("GET", "/ocabra/diagnostics/gpu")
    if code in (401, 403):
        say(f"MAL    la API key no vale ({code}): tiene que ser de un administrador del sistema y sin límites")
        return False
    gpus = diag.get("gpus") or []
    for g in gpus:
        say(f"bien   GPU {g['name']}: {g['used_vram_mb']} de {g['total_vram_mb']} MB usados")
    caselist = (cases or {}).get("casos") or PLAN
    models = get("/ocabra/models")
    small = None
    if any(c.get("model") == SMALL for c in caselist):
        small = os.environ.get("SMALL_MODEL") or next(iter(small_candidates()), (None,))[0]
        if small:
            say("bien   modelo pequeño para comparar motores:", small,
                "(otro: SMALL_MODEL=…; candidatos:", ", ".join(f"{m} {s} GB" for m, s in small_candidates()[:4]) + ")")
        else:
            warn.append(f"no hay ningún modelo de {BACKEND} de menos de {SMALL_MAX_GB} GB: las pruebas "
                        "«pequeno» se saltarán (no lo descargues sin permiso del tester)")
    own_ids = {MODEL, RS_MODEL, small}
    own = [m["model_id"] for m in models if m["model_id"] in own_ids and m["status"] in ("loaded", "loading")]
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
              if m["status"] in ("loaded", "loading") and m["model_id"] not in own_ids and m.get("current_gpu")]
    if loaded:
        bad.append("hay otros modelos cargados en la GPU, descárgalos en el panel: " + ", ".join(loaded))
    free = shutil.disk_usage(HERE).free / 10**9
    if free < 5:
        bad.append(f"solo quedan {free:.1f} GB libres (hacen falta 5)")
    mem = mem_snapshot()
    if mem:
        say("bien   memoria:", ", ".join(f"{k} {mem[k]}" for k in (
            "vram_total_mb", "gtt_total_mb", "MemTotal", "MemAvailable", "ttm_pages_limit_mb") if k in mem))
    if amd_card() is None:
        warn.append("no veo la tarjeta AMD en /sys/class/drm: no se podrán medir VRAM ni GTT")
    if not kernel_lines()[0]:
        warn.append("no se puede leer el log del kernel sin root (dmesg): al acabar, pide al tester "
                    "«sudo dmesg -T | tail -n 400» y guárdalo en resultados*/logs/kernel-sudo.txt")
    flavors = sorted({c["flavor"] for c in caselist if c.get("flavor")} | ({FLAVOR} if FLAVOR else set()))
    plan, warn_up = update_plan(h.get("version"), flavors)
    if any(c.get("engine") == "rs" for c in caselist):
        rs = backend_row("rustingstrata").get("install_status")
        plan.append("RustingStrata: ya instalado" if rs == "installed" else "RustingStrata: se instalará")
    warn += warn_up
    say("\nQué hará «start» con las versiones:")
    for line in plan:
        say("   -", line)
    if cases:
        say(f"\nTanda «{cases['nombre']}»: {len(caselist)} casos, tope {cases.get('budget_min')} min, "
            f"{cases.get('case_max_min')} min por caso; resultados en {OUT}")
    say()
    for w in warn:
        say("aviso ", w)
    for b in bad:
        say("MAL   ", b)
    say("\nTODO LISTO: puedes lanzar «start»" if not bad else "\nNO está listo: arregla lo marcado como MAL")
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
        for _ in range(int(480 / max(POLL_S, 0.01))):  # hasta 8 min; el api se reinicia por el camino
            time.sleep(POLL_S)
            v = get("/health").get("version")
            if at_least(v, WANT_VERSION):
                time.sleep(1.5 * POLL_S)
                log("  oCabra en", v)
                return v
        have = get("/health").get("version")
    if not at_least(have, MIN_VERSION):
        raise RuntimeError(f"oCabra está en {have} y hace falta {MIN_VERSION} o más: actualízalo desde el panel")
    return have


def backend_row(name: str) -> dict:
    return get(f"/ocabra/backends/{name}")


def wait_install(name: str, minutes: float) -> bool:
    end = time.time() + minutes * 60
    while time.time() < end:
        time.sleep(POLL_S)
        st = backend_row(name).get("install_status")
        if st and st != "installing":
            log(" ", name, st)
            return st == "installed"
    return False


def llama_build(backend: str = BACKEND) -> dict:
    for b in get("/ocabra/diagnostics/gpu").get("llamaBuilds") or []:
        if b.get("backend") == backend:
            return {k: b.get(k) for k in ("version", "gpuRuntime", "mesa", "rocm")}
    return {}


def ensure_llama(flavor: str, backend: str = BACKEND, version: str | None = LLAMA_VERSION,
                 minutes: float = 20) -> bool:
    """Deja instalada la build ``flavor`` (y ``version``, si se pide) de ``backend``."""
    if not flavor:
        return True

    def ready() -> bool:
        b = llama_build(backend)
        return b.get("gpuRuntime") == flavor and (not version or str(b.get("version") or "").startswith(version))

    if ready():
        return True
    log("instalando llama.cpp", flavor)
    code, d = req("POST", f"/ocabra/backends/{backend}/install", {"method": "oci", "flavor": flavor})
    if not 200 <= code < 300:
        log("  no se pudo:", code, str(d)[:300])
        return False
    return wait_install(backend, minutes) and ready()


def ensure_rs() -> bool:
    if backend_row("rustingstrata").get("install_status") == "installed":
        return True
    log("instalando rustingstrata")
    code, d = req("POST", "/ocabra/backends/rustingstrata/install", {"method": "source"})
    if not 200 <= code < 300:
        log("  no se pudo:", code, str(d)[:300])
        return False
    return wait_install("rustingstrata", 10)


def snapshot(models: list[str]) -> None:
    """Cómo estaban los modelos que la batería cambia y la build de llama.cpp.
    No se pisa: si la batería se cortó, vale la primera foto."""
    if SNAP.is_file():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    snap = {"version": 2, "builds": {BACKEND: llama_build()}, "models": {}}
    for name in models:
        snap["models"][name] = {"speculative": get_spec(name), "presets": profile(name).get("runtime_presets") or []}
    tmp = SNAP.with_suffix(".tmp")
    tmp.write_text(json.dumps(snap, ensure_ascii=False))
    tmp.replace(SNAP)


PRESET_FIELDS = ("label", "context_mode", "context_tokens", "parallelism", "kv_cache_dtype",
                 "placement_policy", "preferred_gpus", "placement", "enabled", "is_default", "priority")
#: Los que el PATCH de presets deja volver a null. El handler fusiona el PATCH con el preset y lo valida
#: con RuntimePresetCreate (backend/ocabra/core/profile_registry.py, update_runtime_preset): solo admite
#: null en context_tokens (con context_mode «max»), preferred_gpus (sin política preferred/forced) y
#: placement (se vacía entera). Un null en cualquier otro da 400.
NULLABLE = {"context_tokens", "preferred_gpus", "placement"}
#: Lo que la batería cambia de un preset; tras restaurar tiene que coincidir con la foto.
VERIFY_FIELDS = ("context_mode", "context_tokens", "parallelism", "kv_cache_dtype", "placement", "enabled")


def restore_model(name: str, saved: dict, problems: list[str]) -> None:
    set_spec(saved.get("speculative"), name)
    now = {p["preset_key"] for p in profile(name).get("runtime_presets") or []}
    wanted = {p["preset_key"] for p in saved.get("presets") or []}
    if wanted - now:
        # Solo si falta alguno: el auto-setup vuelve a crear los peldaños y abajo se les devuelve su valor.
        auto_setup(name)
        now = {p["preset_key"] for p in profile(name)["runtime_presets"]}
        if now - wanted and wanted:
            problems.append(f"{name}: presets nuevos del auto-setup: {sorted(now - wanted)}")
    for p in saved.get("presets") or []:
        key = p["preset_key"]
        if key not in now:
            problems.append(f"{name}: falta el preset {key}")
            continue
        patch = {}
        for k in PRESET_FIELDS:
            if k not in p:
                continue
            if p[k] is None and k not in NULLABLE:
                problems.append(f"{name}: preset {key}: {k} era null y la API no deja vaciarlo")
                continue
            patch[k] = p[k]  # null incluido: vacía lo que la tanda rellenó
        try:
            patch_preset(key, patch, name)
        except RuntimeError as exc:  # un preset que no vuelve no impide restaurar los demás
            problems.append(f"{name}: preset {key}: {exc}")
    verify_model(name, saved, problems)


def _norm(field: str, value):
    """Como lo guarda la API: ``placement`` sin sus campos null (y null si queda vacía)."""
    if field == "placement":
        return {k: v for k, v in (value or {}).items() if v is not None} or None
    return value


def verify_model(name: str, saved: dict, problems: list[str]) -> None:
    """Vuelve a leer el modelo y lo compara con la foto en lo que la batería cambia."""
    spec = get_spec(name)
    if spec != saved.get("speculative"):
        problems.append(f"{name}: la especulación quedó en {spec} (antes {saved.get('speculative')})")
    current = {p["preset_key"]: p for p in profile(name).get("runtime_presets") or []}
    for p in saved.get("presets") or []:
        cur = current.get(p["preset_key"])
        if cur is None:
            continue  # ya avisado: falta el preset
        for k in VERIFY_FIELDS:
            if k in p and _norm(k, cur.get(k)) != _norm(k, p[k]):
                problems.append(f"{name}: preset {p['preset_key']}: {k} quedó en {cur.get(k)} (antes {p[k]})")


def restore() -> bool:
    try:
        unload_all()
    except Exception:  # noqa: BLE001 — sin conexión: se ve abajo
        pass
    if not SNAP.is_file():
        log("no hay nada que restaurar")
        return True
    snap, problems = json.loads(SNAP.read_text()), []
    if "models" not in snap:  # foto de la primera tanda
        snap = {"builds": {BACKEND: snap.get("build") or {}},
                "models": {MODEL: {"speculative": snap.get("speculative"), "presets": snap.get("presets")}}}
    for backend, build in (snap.get("builds") or {}).items():
        try:
            old = (build or {}).get("gpuRuntime")
            if old and llama_build(backend).get("gpuRuntime") != old and not ensure_llama(old, backend, None):
                problems.append(f"llama.cpp ({backend}) no volvió a {old}")
        except Exception as exc:  # noqa: BLE001
            problems.append(f"llama.cpp ({backend}): {exc}")
    for name, saved in (snap.get("models") or {}).items():
        try:
            restore_model(name, saved, problems)
        except Exception as exc:  # noqa: BLE001
            problems.append(f"{name}: {exc}")
    for p in problems:
        log("  ATENCIÓN al restaurar:", p)
    if not problems:
        SNAP.rename(SNAP.with_name("antes-restaurado.json"))
        log("nodo restaurado")
    save({"restore": problems or "ok", "t": time.time()})
    return not problems


# --- Ejecución --------------------------------------------------------------------


def finished(label: str) -> bool:
    """Ya está: salió bien, era un fallo esperable, o ya se repitió una vez."""
    recs = [r for r in records() if r.get("label") == label]
    return any(r.get("completo", not r.get("error")) for r in recs) or len(recs) >= 2


def run(extra: bool, cases: dict | None = None) -> int:
    def on_term(*_):
        raise Stop

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, on_term)
    if cases:
        plan = cases["casos"]
        budget = float(os.environ.get("BUDGET_MIN") or cases.get("budget_min") or 50)
        cap = float(cases.get("case_max_min") or 8) * 60
    else:
        plan = EXTRA if extra else PLAN
        budget, cap = (75 if extra else BUDGET_MIN), None
    if os.environ.get("ONLY"):
        plan = [e for e in (plan if cases else PLAN + EXTRA) if e["label"] in os.environ["ONLY"].split(",")]
    deadline = time.time() + budget * 60
    failed = None
    state(status="en marcha", pid=os.getpid(), started=time.time(), step="preparando", total=len(plan), error=None,
          deadline=deadline)
    try:
        small = resolve_small() if any(e.get("model") == SMALL for e in plan) else None
        plan = [{**e, "model": small} if e.get("model") == SMALL else e for e in plan]
        if small:
            TOUCHED.append(small)
        version = ensure_version()
        # Solo se cambian el modelo grande (presets y especulación); el pequeño va «tal cual».
        snapshot([MODEL])
        first = next((e.get("flavor") for e in plan if e.get("engine", "llama") == "llama"), None) or FLAVOR
        if cases is None and not ensure_llama(FLAVOR):
            log("sigo con la build de llama.cpp que hay:", llama_build())
        rs_ok = ensure_rs() if any(e.get("engine") == "rs" for e in plan) else False
        unload_all()
        base_used = gpu0().get("used_vram_mb")
        save({"start": {"version": version, "build": llama_build(), "first_flavor": first, "small_model": small,
                        "cases": cases.get("nombre") if cases else ("extra" if extra else "plan"),
                        "rustingstrata": backend_row("rustingstrata"), "model": MODEL, "system": system_info(),
                        "gpu": get("/ocabra/diagnostics/gpu")}, "t": time.time()})
        longest = KEEP_FREE_MIN * 60 if not cases else 90
        for i, exp in enumerate(plan, 1):
            if finished(exp["label"]):
                log("ya medida:", exp["label"])
                continue
            left = deadline - time.time()
            if left < (min(cap, longest) if cap else longest):
                log("no da tiempo a más pruebas; quedan:", ", ".join(e["label"] for e in plan[i - 1:]
                                                                      if not finished(e["label"])))
                break
            if exp.get("model") is None and "model" in exp:
                save({"label": exp["label"], "engine": "llama", "tarea": exp.get("tarea"), "completo": True,
                      "error": "no hay modelo pequeño en este nodo"})
                continue
            if exp.get("engine") == "rs" and not rs_ok:
                save({"label": exp["label"], "engine": "rs", "error": "rustingstrata no se pudo instalar"})
                continue
            if exp.get("engine", "llama") == "llama" and exp.get("flavor"):
                state(step=f"{i}/{len(plan)} instalando {exp['flavor']}")
                backend = (exp.get("model") or MODEL).split("/", 1)[0]
                if not ensure_llama(exp["flavor"], backend, minutes=max(1.0, min(20.0, left / 60))):
                    save({"label": exp["label"], "engine": "llama", "tarea": exp.get("tarea"),
                          "error": f"no se pudo instalar {exp['flavor']}", "build": llama_build(backend)})
                    continue
            if exp.get("same_as"):
                ref = [r for r in records() if r.get("label") == exp["same_as"] and r.get("preset_final")]
                if ref:
                    pf = ref[-1]["preset_final"]
                    exp = {**exp, "preset": {"context_tokens": pf["context_tokens"], "parallelism": pf["parallelism"],
                                             "kv_cache_dtype": pf["kv_cache_dtype"], "placement": pf["placement"]}}
            state(step=f"{i}/{len(plan)} {exp['label']}")
            case_cap = min(cap, max(30.0, deadline - time.time())) if cap else None
            longest = max(longest, experiment(exp, case_cap, base_used)["dur_s"])
        else:
            # Si sobra tiempo, se repite la mejor de cada motor: dice cuánto varía la medida.
            for engine in ("llama", "rs") if not cases and not extra else ():
                ok = [r for r in records() if r.get("engine") == engine and not r.get("error")
                      and (r.get("bench") or {}).get("tg_mean") and r.get("exp") in plan]
                if ok and time.time() + longest < deadline:
                    best = max(ok, key=lambda r: r["bench"]["tg_mean"])["exp"]
                    state(step=f"repetición de {best['label']}")
                    experiment({**best, "label": best["label"] + "-repetida"})
    except Stop:
        failed = "parada a petición"
    except Exception as exc:  # noqa: BLE001
        failed = f"{type(exc).__name__}: {exc}"
    disarm()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)  # restaurar no se interrumpe
    if failed:
        log("PARADA:", failed)
    state(step="restaurando")
    try:
        ok = restore()
    except Exception as exc:  # noqa: BLE001
        log("  ATENCIÓN al restaurar:", exc)
        ok = False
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


def pack() -> int:
    write_summary()
    key = api_key()
    for f in OUT.rglob("*"):
        if f.is_file() and key and len(key) >= 6 and key.encode() in f.read_bytes():
            print(f"NO empaqueto: {f} contiene la API key. Bórrala de ese fichero y repite.")
            return 1
    dest = HERE / f"{OUT.name.replace('resultados', 'resultados-ocabra', 1)}-{time.strftime('%Y%m%d-%H%M')}.tar.gz"
    with tarfile.open(dest, "w:gz") as tar:
        tar.add(OUT, arcname=OUT.name)
    print(dest)
    return 0


def main() -> int:
    cmd, args = (sys.argv[1] if len(sys.argv) > 1 else "help"), sys.argv[2:]
    cases = None
    if "--casos" in args:
        i = args.index("--casos")
        if i + 1 >= len(args):
            print("falta el fichero detrás de --casos")
            return 1
        cases = load_cases(args[i + 1])
        if not os.environ.get("RESULTS_DIR"):
            set_out(HERE / f"resultados-{cases['nombre']}")
    elif not os.environ.get("RESULTS_DIR") and cmd not in ("start", "check") and POINTER.is_file():
        set_out(Path(json.loads(POINTER.read_text())["out"]))
    if cmd == "check":
        return 0 if check(cases) else 1
    if cmd in ("start", "restore", "external") and running_pid():
        print("la batería ya está en marcha: mira «status»")
        return 1
    if cmd == "start":
        if not check(cases):
            return 1
        OUT.mkdir(parents=True, exist_ok=True)
        POINTER.write_text(json.dumps({"out": str(OUT)}))
        state(status="en marcha", step="arrancando", started=time.time(), pid=None, error=None)
        with (OUT / "run.log").open("a") as fh:
            p = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_run", *args], stdout=fh,
                                 stderr=fh, stdin=subprocess.DEVNULL, start_new_session=True)
        state(pid=p.pid)
        print("\nEn marcha en segundo plano. Consulta «python3 bateria.py status» cada pocos minutos.")
        return 0
    if cmd == "_run":
        return run("--extra" in args, cases)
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
        return pack()
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
