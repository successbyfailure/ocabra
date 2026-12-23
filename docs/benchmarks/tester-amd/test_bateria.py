"""Pruebas en seco de bateria.py contra una API de oCabra falsa (solo biblioteca estándar).

    python3 -m unittest docs/benchmarks/tester-amd/test_bateria.py -v

Cada prueba copia el script a una carpeta temporal (ahí escribe resultados), arranca
una API falsa en un puerto libre y un sysfs de amdgpu falso, y lanza la batería de
verdad, en segundo plano, como lo haría el agente del tester. Cubre: una carga que
falla no aborta, reanudar tras un corte, restaurar tras ``stop``, topes por caso y
total, que la API key no sale en ningún fichero ni en el tar, y que no hay DELETE.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

SRC = Path(__file__).resolve().parent
KEY = "sk-ocabra-PRUEBA-0123456789abcdef"
BIG = "llamacpp_mks/qwen4-35b-a3b-gsq-rco-q3_k_xl"
SMALL = "llamacpp_mks/peque-4b-q4_k_m"
GB = 1 << 30
# Lo que acepta RuntimePresetUpdate / PresetPlacement (extra="forbid" en backend/ocabra/schemas/profiles.py).
PRESET_KEYS = {"label", "context_mode", "context_tokens", "parallelism", "kv_cache_dtype", "placement_policy",
               "preferred_gpus", "placement", "enabled", "is_default", "priority"}
# Tras fusionar con el preset, RuntimePresetCreate solo deja a null estos (profile_registry.update_runtime_preset).
NULLABLE = {"context_tokens", "preferred_gpus", "placement"}
PLACEMENT_KEYS = {"split_policy", "split_mode", "tensor_split", "gpu_layers", "n_cpu_moe", "moe_cache_mib", "mmap",
                  "ubatch_size", "auto"}


def preset(key, ctx, default, prio, cache):
    return {"id": key, "profile_id": "perfil-35b", "preset_key": key, "label": f"AMD · {key}",
            "context_mode": "fixed", "context_tokens": ctx, "parallelism": 4, "kv_cache_dtype": "q8",
            "placement_policy": "forced", "preferred_gpus": [0],
            "placement": {"split_policy": None, "split_mode": None, "tensor_split": None, "gpu_layers": None,
                          "n_cpu_moe": 41, "moe_cache_mib": cache, "mmap": None, "ubatch_size": 1024, "auto": True},
            "enabled": True, "is_default": default, "priority": prio}


class Fake:
    """Estado de la API falsa. ``vulkan`` + ``mmap: false`` = ErrorDeviceLost, como el 22-12."""

    def __init__(self, sysfs: Path):
        self.sysfs = sysfs
        self.lock = threading.Lock()
        self.flavor = "rocm"
        self.presets = [preset("normal", 45056, True, 10, 2560), preset("extended", 221184, False, 20, None)]
        self.spec = None
        self.loaded: set[str] = set()
        self.deletes: list[str] = []
        self.rejected: list = []
        self.auth_bad = 0
        self.stall_chat_ctx = 777  # un preset con este contexto deja el chat colgado (tope por caso)
        self.logs: list[dict] = []

    def snapshot(self):
        """Para comparar: placement sin campos null (así la guarda la API real)."""
        presets = copy.deepcopy(self.presets)
        for p in presets:
            p["placement"] = {k: v for k, v in (p["placement"] or {}).items() if v is not None} or None
        return {"flavor": self.flavor, "spec": self.spec, "presets": presets}

    def presets_out(self):
        """Como RuntimePresetOut: placement con todos sus campos (o null)."""
        out = copy.deepcopy(self.presets)
        for p in out:
            if p["placement"] is not None:
                p["placement"] = {k: p["placement"].get(k) for k in sorted(PLACEMENT_KEYS)}
        return out

    def default(self):
        return next(p for p in self.presets if p["is_default"])

    def gtt(self, mb):
        (self.sysfs / "class/drm/card0/device/mem_info_gtt_used").write_text(str(mb << 20))

    def build(self):
        return {"backend": "llamacpp_mks", "version": "e1cc7c594b", "gpuRuntime": self.flavor,
                "mesa": "25.0.7-2~bpo12+1" if self.flavor == "vulkan" else None,
                "rocm": "7.2.4" if self.flavor == "rocm" else None}


def handler_for(fake: Fake):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return json.loads(self.rfile.read(n) or b"{}") if n else {}

        def _auth(self):
            if self.headers.get("Authorization") != "Bearer " + KEY:
                fake.auth_bad += 1
                self._json(401, {"detail": "bad key"})
                return False
            return True

        def do_DELETE(self):
            fake.deletes.append(self.path)
            self._json(200, {})

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            if path == "/health":
                return self._json(200, {"version": "0.218.2"})
            if not self._auth():
                return
            if path == "/ocabra/diagnostics/gpu":
                return self._json(200, {"gpus": [{"index": 0, "name": "AMD Radeon (1002:73ef)", "total_vram_mb": 8176,
                                                  "free_vram_mb": 8161, "used_vram_mb": 15}],
                                        "llamaBuilds": [fake.build()], "problems": []})
            if path == "/ocabra/models":
                return self._json(200, [
                    {"model_id": BIG, "status": "loaded" if BIG in fake.loaded else "configured",
                     "disk_size_bytes": 38 * 10**9, "current_gpu": None},
                    {"model_id": SMALL, "status": "configured", "disk_size_bytes": int(2.5e9), "current_gpu": None},
                    {"model_id": "llamacpp_mks/qwen3-embedding-0.6b", "status": "configured",
                     "disk_size_bytes": int(0.6e9), "current_gpu": None},
                ])
            if path == f"/ocabra/models/{BIG}":
                return self._json(200, {"model_id": BIG, "extra_config": {"llama_cpp": {
                    "model_path": "/data/models/q.gguf", "speculative": fake.spec}}})
            if path == f"/ocabra/models/{BIG}/profiles":
                return self._json(200, [{"profile_id": "perfil-35b", "is_default": True,
                                         "runtime_presets": fake.presets_out()}])
            if path == f"/ocabra/models/{SMALL}/profiles":
                return self._json(200, [{"profile_id": "perfil-4b", "is_default": True, "runtime_presets": [
                    {**preset("normal", 32768, True, 10, None), "profile_id": "perfil-4b"}]}])
            if path == f"/ocabra/models/{SMALL}":
                return self._json(200, {"model_id": SMALL, "extra_config": {"llama_cpp": {}}})
            if path.startswith("/ocabra/backends/"):
                return self._json(200, {"install_status": "installed"})
            if path == "/ocabra/diagnostics/worker-logs":
                return self._json(200, fake.logs)
            if path.startswith("/ocabra/diagnostics/worker-logs/"):
                body = ("I srv load_model: loading model\n"
                        "D http: Authorization: Bearer " + KEY + "\n"  # un log que filtra la clave
                        "radv/amdgpu: Not enough memory for command submission.\n").encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/ocabra/system/update":
                return self._json(200, {"deployment": {"can_apply": True}})
            return self._json(404, {"detail": "no existe " + path})

        def do_PATCH(self):
            if not self._auth():
                return
            path, body = unquote(urlparse(self.path).path), self._body()
            with fake.lock:
                if path == f"/ocabra/models/{BIG}":
                    sec = (body.get("extra_config") or {}).get("llama_cpp") or {}
                    if "speculative" in sec:
                        fake.spec = sec["speculative"]
                    return self._json(200, {"model_id": BIG})
                if path.startswith("/ocabra/profiles/perfil-35b/runtime-presets/"):
                    key = path.rsplit("/", 1)[1]
                    p = next((x for x in fake.presets if x["preset_key"] == key), None)
                    if p is None:
                        return self._json(404, {"detail": "no preset"})
                    bad = set(body) - PRESET_KEYS | set(body.get("placement") or {}) - PLACEMENT_KEYS
                    if bad:
                        fake.rejected.append(sorted(bad))
                        return self._json(422, {"detail": f"extra fields not permitted: {sorted(bad)}"})
                    merged = {**p, **body}
                    nulls = sorted(k for k in body if body[k] is None and k not in NULLABLE)
                    if nulls or merged["context_mode"] == "fixed" and merged["context_tokens"] is None \
                            or merged["context_mode"] == "max" and merged["context_tokens"] is not None \
                            or merged["placement_policy"] in ("preferred", "forced") and not merged["preferred_gpus"]:
                        return self._json(400, {"detail": f"invalid merged preset (null: {nulls})"})
                    if body.get("placement") is not None:  # se guarda sin los campos null
                        body = {**body, "placement": {k: v for k, v in body["placement"].items() if v is not None}
                                or None}
                    p.update(body)
                    if body.get("is_default"):
                        for x in fake.presets:
                            x["is_default"] = x is p
                    return self._json(200, p)
                if path.startswith("/ocabra/profiles/perfil-4b/"):
                    raise AssertionError("la batería no debe tocar el modelo pequeño")
            return self._json(404, {"detail": "no existe " + path})

        def do_POST(self):
            if not self._auth():
                return
            path, body = unquote(urlparse(self.path).path), self._body()
            if path == "/v1/chat/completions":
                return self._chat(body)
            if path.startswith("/ocabra/backends/llamacpp_mks/install"):
                fake.flavor = body["flavor"]
                return self._json(202, {"ok": True})
            if path.endswith("/unload"):
                fake.loaded.discard(path[len("/ocabra/models/"):-len("/unload")])
                return self._json(200, {})
            if path.endswith("/auto-setup"):
                rungs = [{"key": "normal", "context": 49152,
                          "placement": {"n_cpu_moe": 41, "moe_cache_mib": 2304, "mmap": False, "ubatch_size": 2048}}]
                if body.get("apply"):
                    with fake.lock:
                        for p in fake.presets:
                            p["placement"] = {**(p["placement"] or {}), "mmap": False, "ubatch_size": 2048}
                return self._json(200, {"rungs": rungs, "warnings": []})
            if path.endswith("/auto-placement"):
                return self._json(200, {"fits": True, "placement": {"n_cpu_moe": 41, "moe_cache_mib": 3584},
                                        "hostMb": 38819, "vramByGpu": {"0": 5508}})
            if path.endswith("/load"):
                name = path[len("/ocabra/models/"):-len("/load")]
                fake.logs.append({"name": f"worker-{len(fake.logs)}.log", "modified": time.time()})
                if name == BIG and fake.flavor == "vulkan" and fake.default()["placement"].get("mmap") is False:
                    fake.gtt(12000)  # el GTT se llena y la GPU se pierde
                    time.sleep(1.0)
                    fake.gtt(40)
                    return self._json(503, {"error": {"message": "worker exited rc=1 log_tail=radv/amdgpu: Not "
                                                      "enough memory for command submission. Authorization: Bearer "
                                                      + KEY}})
                fake.loaded.add(name)
                return self._json(200, {"status": "loaded", "vram_used_mb": 7400})
            if path == "/ocabra/models":
                return self._json(200, {})
            return self._json(404, {"detail": "no existe " + path})

        def _chat(self, body):
            if body["model"] == BIG and fake.default()["context_tokens"] == fake.stall_chat_ctx:
                time.sleep(30)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            n = min(int(body.get("max_tokens") or 8), 12)
            for i in range(n):
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": f"t{i} "}}]}).encode()
                                 + b"\n\n")
                time.sleep(0.002)
            usage = {"prompt_tokens": len(body["messages"][0]["content"]) // 4, "completion_tokens": n}
            self.wfile.write(b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.close_connection = True

    return H


def make_sysfs(root: Path) -> None:
    dev = root / "class/drm/card0/device"
    dev.mkdir(parents=True)
    for name, value in {"vendor": "0x1002", "mem_info_vram_total": str(8176 << 20),
                        "mem_info_vram_used": str(15 << 20), "mem_info_vis_vram_total": str(8176 << 20),
                        "mem_info_vis_vram_used": str(15 << 20), "mem_info_gtt_total": str(11990 << 20),
                        "mem_info_gtt_used": str(40 << 20), "gpu_busy_percent": "3"}.items():
        (dev / name).write_text(value + "\n")
    ttm = root / "module/ttm/parameters"
    ttm.mkdir(parents=True)
    (ttm / "pages_limit").write_text(str(11990 * 256) + "\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="bateria-test-"))
        for f in ("bateria.py", "tanda2.json"):
            shutil.copy(SRC / f, self.dir / f)
        make_sysfs(self.dir / "sys")
        self.fake = Fake(self.dir / "sys")
        self.initial = self.fake.snapshot()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(self.fake))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.env = {**os.environ, "OCABRA_URL": f"http://127.0.0.1:{self.server.server_port}",
                    "OCABRA_API_KEY": KEY, "POLL_S": "0.05", "BATERIA_SYSFS": str(self.dir / "sys")}
        for k in ("RESULTS_DIR", "ONLY", "BUDGET_MIN", "SMALL_MODEL", "MODEL"):
            self.env.pop(k, None)

    def tearDown(self):
        pid = self.pid()
        if pid:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def cli(self, *args, env=None):
        p = subprocess.run([sys.executable, "-I", str(self.dir / "bateria.py"), *args], cwd=self.dir,
                           env={**self.env, **(env or {})}, capture_output=True, text=True, timeout=120)
        return p.returncode, p.stdout + p.stderr

    def out(self, name="tanda2") -> Path:
        return self.dir / f"resultados-{name}"

    def pid(self, name="tanda2"):
        f = self.out(name) / "state.json"
        return json.loads(f.read_text()).get("pid") if f.is_file() else None

    def wait(self, timeout=90):
        end = time.time() + timeout
        while time.time() < end:
            code, text = self.cli("status")
            if code != 2:
                return code, text
            time.sleep(0.3)
        self.fail("la batería no terminó a tiempo")

    def recs(self, name="tanda2"):
        f = self.out(name) / "results.jsonl"
        return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.is_file() else []

    def cases(self, name="tanda2"):
        return [r for r in self.recs(name) if r.get("label")]

    def assert_restored(self):
        self.assertEqual(self.fake.snapshot(), self.initial)

    def assert_no_key(self, where: Path):
        for f in where.rglob("*"):
            if f.is_file():
                self.assertNotIn(KEY.encode(), f.read_bytes(), f"la clave sale en {f}")

    def write_cases(self, casos, **kw):
        spec = json.loads((self.dir / "tanda2.json").read_text())
        spec.update({"nombre": "mini", "casos": casos, **kw})
        (self.dir / "mini.json").write_text(json.dumps(spec))


class TandaCompleta(Base):
    def test_fallo_de_carga_no_aborta_y_todo_se_restaura(self):
        code, text = self.cli("check", "--casos", "tanda2.json")
        self.assertEqual(code, 0, text)
        self.assertIn(SMALL, text)  # elige el pequeño, no el de embeddings
        self.assertIn("gtt_total_mb 11990", text)
        code, text = self.cli("start", "--casos", "tanda2.json")
        self.assertEqual(code, 0, text)
        code, text = self.wait()
        self.assertEqual(code, 0, text)
        by = {r["label"]: r for r in self.cases()}
        plan = [c["label"] for c in json.loads((self.dir / "tanda2.json").read_text())["casos"]]
        self.assertEqual(sorted(by), sorted(plan))
        # Con Vulkan y mmap false falla; con mmap, carga. Con ROCm, carga.
        for label in ("n55-nommap-1", "n55-nommap-2", "n55-mtp2-nommap"):
            self.assertIn("no cargó", by[label]["error"])
            self.assertTrue(by[label]["completo"])
            self.assertGreaterEqual(by[label]["carga_equipo"]["gtt_mb"]["max"], 12000)
            self.assertEqual(by[label]["antes_carga"]["gtt_total_mb"], 11990)
            self.assertTrue(by[label]["recuperacion"]["ok"])
        for label in ("n55-mmap-1", "n55-mmap-2", "n55-mtp2-mmap", "n55-rocm-nommap", "vk-35b-32k", "rocm-pequeno"):
            self.assertNotIn("error", by[label], label)
            self.assertTrue(by[label]["bench"]["calentar"]["completion_tokens"])
        self.assertEqual(by["n55-mmap-1"]["preset"]["placement"]["mmap"], True)
        self.assertEqual(by["n55-nommap-1"]["preset"]["placement"]["mmap"], False)
        self.assertEqual(by["n55-nommap-1"]["preset"]["context_tokens"], 49152)
        self.assertEqual(by["n55-mtp2-nommap"]["llama_cpp"]["speculative"]["draft_n"], 2)
        self.assertEqual(by["rocm-35b-32k"]["build"]["gpuRuntime"], "rocm")
        self.assertEqual(by["vk-35b-32k"]["build"]["gpuRuntime"], "vulkan")
        self.assertEqual(by["vk-35b-32k"]["preset"]["placement"], by["rocm-35b-32k"]["preset_final"]["placement"])
        self.assertEqual(by["vk-pequeno"]["model"], SMALL)
        self.assertIn("rungs", by["n55-propuesta-vulkan"]["propuesta"])
        resumen = (self.out() / "resumen.md").read_text()
        self.assertIn("Cargas y memoria", resumen)
        self.assertIn("no carga", resumen)
        self.assertIn("ROCm 7.2.4", resumen)
        self.assertIn("Mesa 25.0.7", resumen)
        self.assert_restored()  # vuelve a ROCm, presets y especulación como estaban
        self.assertEqual(self.fake.deletes, [])
        self.assertEqual(self.fake.rejected, [])
        self.assertEqual(self.fake.auth_bad, 0)
        # La clave no sale ni en resultados ni en el tar (el log del worker y el error la traían).
        self.assertIn("Bearer ***", (self.out() / "logs" / "n55-nommap-1.log").read_text())
        self.assert_no_key(self.out())
        code, text = self.cli("pack")
        self.assertEqual(code, 0, text)
        tar = Path(text.strip().splitlines()[-1])
        with tarfile.open(tar) as t:
            for m in t.getmembers():
                if m.isfile():
                    self.assertNotIn(KEY.encode(), t.extractfile(m).read(), m.name)
            self.assertFalse([m for m in t.getnames() if "ocabra_key" in m])


class Reanudar(Base):
    def test_corte_en_seco_restore_y_reanudar(self):
        self.assertEqual(self.cli("start", "--casos", "tanda2.json")[0], 0)
        end = time.time() + 60
        while len(self.cases()) < 6 and time.time() < end:
            time.sleep(0.05)
        os.kill(self.pid(), signal.SIGKILL)  # se apaga el PC a medias: nadie restaura
        time.sleep(0.3)
        before = {r["label"] for r in self.cases()}
        code, text = self.cli("status")
        self.assertEqual(code, 1)
        self.assertIn("CORTADA", text)
        self.assertNotEqual(self.fake.snapshot(), self.initial)
        code, text = self.cli("restore")
        self.assertEqual(code, 0, text)
        self.assert_restored()
        self.assertEqual(self.cli("start", "--casos", "tanda2.json")[0], 0)
        code, text = self.wait()
        self.assertEqual(code, 0, text)
        counts = {}
        for r in self.cases():
            counts[r["label"]] = counts.get(r["label"], 0) + 1
        for label in before:
            self.assertEqual(counts[label], 1, f"{label} se repitió")
        self.assertEqual(len(counts), len(json.loads((self.dir / "tanda2.json").read_text())["casos"]))
        self.assertIn("ya medida", (self.out() / "run.log").read_text())
        self.assert_restored()

    def test_stop_restaura(self):
        self.assertEqual(self.cli("start", "--casos", "tanda2.json")[0], 0)
        end = time.time() + 60
        while len(self.cases()) < 7 and time.time() < end:  # ya en Vulkan, con presets cambiados
            time.sleep(0.05)
        code, text = self.cli("stop")
        self.assertEqual(code, 0, text)
        code, text = self.wait()
        self.assertEqual(code, 1)
        self.assertIn("parada a petición", text)
        self.assert_restored()


class Topes(Base):
    def test_tope_por_caso_y_sigue(self):
        stall = {"context_tokens": 777, "parallelism": 1, "kv_cache_dtype": "q8",
                 "placement": {"n_cpu_moe": 41, "mmap": None, "auto": True}}
        self.write_cases([
            {"label": "cuelga", "flavor": "vulkan", "preset": stall, "adjust": False, "bench": "carga"},
            {"label": "despues", "flavor": "vulkan", "preset": "auto-1222-mmap", "adjust": False, "bench": "carga"},
        ], case_max_min=0.05)
        self.assertEqual(self.cli("start", "--casos", "mini.json")[0], 0)
        code, text = self.wait(60)
        self.assertEqual(code, 0, text)
        by = {}
        for r in self.cases("mini"):
            by.setdefault(r["label"], []).append(r)
        self.assertTrue(by["cuelga"][0]["error"].startswith("CaseTimeout"))
        self.assertLess(by["cuelga"][0]["dur_s"], 15)
        self.assertEqual(len(by["cuelga"]), 1)
        self.assertNotIn("error", by["despues"][0])
        self.assert_restored()
        # Al reanudar se repite una vez lo que falló (retry por defecto) y ya no más.
        for _ in range(2):
            self.assertEqual(self.cli("start", "--casos", "mini.json")[0], 0)
            self.wait(60)
        labels = [r["label"] for r in self.cases("mini")]
        self.assertEqual((labels.count("cuelga"), labels.count("despues")), (2, 1))
        self.assert_restored()

    def test_tope_total(self):
        self.assertEqual(self.cli("start", "--casos", "tanda2.json")[0], 0)
        code, text = self.wait()
        self.assertEqual(code, 0)
        self.fake.__init__(self.dir / "sys")  # segunda tanda desde cero, con 3 s de presupuesto
        shutil.rmtree(self.out())
        self.assertEqual(self.cli("start", "--casos", "tanda2.json", env={"BUDGET_MIN": "0.05"})[0], 0)
        code, text = self.wait()
        self.assertEqual(code, 0, text)
        self.assertIn("no da tiempo a más pruebas", (self.out() / "run.log").read_text())
        self.assertLess(len(self.cases()), 13)
        self.assert_restored()


class PrimeraTanda(Base):
    def test_sin_casos_sigue_como_antes(self):
        code, text = self.cli("start", env={"ONLY": "llama-auto"})
        self.assertEqual(code, 0, text)
        code, text = self.wait()
        self.assertEqual(code, 0, text)
        recs = self.cases("")  # resultados/ a secas
        self.assertEqual([r["label"] for r in recs], ["llama-auto"])
        self.assertIn("no cargó", recs[0]["error"])  # el auto-setup falso propone mmap false
        self.assert_restored()

    def out(self, name="tanda2") -> Path:
        return self.dir / ("resultados" if name == "" else f"resultados-{name}")

    def pid(self, name=""):
        return super().pid(name)


class RestaurarNulos(Base):
    """El preset original tenía campos a null: hay que volver a vaciarlos, no dejar los de la tanda."""

    def nulls(self, **extra):
        p = self.fake.presets[0]  # el principal, el que la tanda reescribe
        p.update({"context_mode": "max", "context_tokens": None, "placement_policy": "auto",
                  "preferred_gpus": None, "placement": None, **extra})
        self.initial = self.fake.snapshot()

    def test_campos_null_se_vacian_y_se_comprueba(self):
        self.nulls()
        self.write_cases([{"label": "auto", "flavor": "vulkan", "bench": "carga"},  # auto-setup
                          {"label": "fijo", "flavor": "vulkan", "preset": "fijo-32k", "bench": "carga"}])
        self.assertEqual(self.cli("start", "--casos", "mini.json")[0], 0)
        code, text = self.wait()
        self.assertEqual(code, 0, text)
        self.assert_restored()
        self.assertIn("nodo restaurado", (self.out("mini") / "run.log").read_text())

    def test_null_que_la_api_no_deja_vaciar_se_avisa(self):
        self.nulls(kv_cache_dtype=None)  # la API no deja volver a null: queda en q8
        self.write_cases([{"label": "fijo", "flavor": "vulkan", "preset": "fijo-32k", "bench": "carga"}])
        self.assertEqual(self.cli("start", "--casos", "mini.json")[0], 0)
        code, text = self.wait()
        self.assertEqual(code, 1, text)
        log = (self.out("mini") / "run.log").read_text()
        self.assertNotIn("nodo restaurado", log)
        self.assertIn("kv_cache_dtype", log)
        self.assertTrue((self.out("mini") / "antes.json").is_file())  # la foto sigue para otro «restore»
        # Lo demás sí volvió: solo queda distinto lo que la API no deja vaciar.
        now = self.fake.snapshot()["presets"][0]
        self.assertEqual((now["context_mode"], now["context_tokens"], now["placement"]), ("max", None, None))
        self.assertEqual(now["kv_cache_dtype"], "q8")


class SinRed(unittest.TestCase):
    def test_delete_bloqueado_y_redaccion(self):
        spec = importlib.util.spec_from_file_location("bateria_mod", SRC / "bateria.py")
        mod = importlib.util.module_from_spec(spec)
        os.environ["OCABRA_API_KEY"] = KEY
        try:
            spec.loader.exec_module(mod)
            with self.assertRaises(RuntimeError):
                mod.req("DELETE", "/ocabra/models/x")
            self.assertEqual(mod.redact(f"a {KEY} b Bearer abcdefghijkl"), "a *** b Bearer ***")
        finally:
            os.environ.pop("OCABRA_API_KEY", None)


if __name__ == "__main__":
    unittest.main()
