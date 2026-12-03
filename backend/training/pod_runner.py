"""Ejecuta un trabajo de entrenamiento en un pod y se lo cuenta al hub.

Lo arranca el pod con la imagen de Unsloth (el hub lo pasa en el comando de
inicio). Con ``OCABRA_TRAINING_URL`` (``<hub>/ocabra/training/pod/<job>``) y
``OCABRA_TRAINING_TOKEN``:

1. descarga el paquete del trabajo (``job.json``, ``train.py`` y el dataset);
2. ejecuta ``train.py`` y envía al hub sus eventos y el log por lotes;
3. sube los artefactos (``report.json``, el GGUF LoRA y el adaptador);
4. avisa del final y espera a que el hub termine el pod.

Solo librería estándar: tiene que funcionar antes de saber qué trae la imagen.
El pod no expone puertos: todo va del pod al hub.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ["OCABRA_TRAINING_URL"].rstrip("/")
TOKEN = os.environ["OCABRA_TRAINING_TOKEN"]
WORK = Path(os.environ.get("OCABRA_TRAINING_DIR", "/workspace/job"))
# Lo que se sube, en este orden: lo pequeño primero, por si el resto falla.
UPLOADS = ("report.json", "*.gguf", "lora/adapter_config.json", "lora/adapter_model.safetensors")


def request(method: str, path: str, data: bytes | None = None, *, ctype: str = "application/json",
            timeout: float = 120, attempts: int = 30) -> bytes:  # fmt: skip
    """Petición al hub con reintentos: un corte de red no debe perder el trabajo."""
    delay = 2.0
    for attempt in range(attempts):
        req = urllib.request.Request(BASE + path, data=data, method=method)
        req.add_header("Authorization", f"Bearer {TOKEN}")
        if data is not None:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404, 409) or attempt == attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == attempts - 1:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise RuntimeError("unreachable")


class Shipper:
    """Junta eventos y líneas de log y los manda al hub cada pocos segundos."""

    def __init__(self) -> None:
        self.events: list[dict] = []
        self.lines: list[str] = []
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def add(self, line: str) -> None:
        with self.lock:
            if line.startswith("@@ "):
                try:
                    self.events.append(json.loads(line[3:]))
                    return
                except ValueError:
                    pass
            self.lines.append(line[:4000])

    def flush(self) -> None:
        with self.lock:
            events, lines = self.events, self.lines
            self.events, self.lines = [], []
        if not events and not lines:
            return
        body = json.dumps({"events": events, "log": lines}).encode()
        try:
            request("POST", "/events", body, attempts=5)
        except Exception as exc:  # noqa: BLE001 — se vuelven a intentar en el siguiente envío
            print(f"[pod_runner] no se pudo enviar al hub: {exc}", flush=True)
            with self.lock:
                self.events[:0], self.lines[:0] = events, lines[-2000:]

    def loop(self) -> None:
        while not self.stop.wait(5):
            self.flush()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=10)
        self.flush()


CHUNK = 8 * 2**20


def upload(out: Path, shipper: Shipper) -> None:
    """Sube los artefactos en trozos de 8 MiB (``?offset=``; el último con
    ``final=1``): un proxy delante del hub puede limitar el tamaño del cuerpo
    y un corte solo obliga a repetir un trozo."""
    for pattern in UPLOADS:
        for path in sorted(out.glob(pattern)):
            rel = path.relative_to(out).as_posix()
            size = path.stat().st_size
            shipper.add(f"[pod_runner] subiendo {rel} ({size / 2**20:.1f} MiB)")
            shipper.flush()
            with path.open("rb") as handle:
                offset = 0
                while True:
                    data = handle.read(CHUNK)
                    final = offset + len(data) >= size
                    query = f"?offset={offset}" + ("&final=1" if final else "")
                    request(
                        "PUT",
                        f"/artifacts/{rel}{query}",
                        data,
                        ctype="application/octet-stream",
                        timeout=300,
                        attempts=10,
                    )
                    offset += len(data)
                    if final:
                        break


class CheckpointUploader:
    """Sube al hub cada checkpoint del entrenador mientras sigue entrenando.

    Empaqueta ``checkpoint-<paso>`` (adaptador, optimizador, scheduler,
    estado) y lo sube en trozos como ``checkpoint.tar.gz``; si llega otro antes
    de acabar, el viejo se abandona (vale el último). Si el pod muere, el hub
    conserva el último completo para reanudar.
    """

    def __init__(self, shipper: Shipper) -> None:
        self.shipper = shipper
        self.pending: tuple[Path, int] | None = None
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stopping = False
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def submit(self, path: Path, step: int) -> None:
        with self.lock:
            self.pending = (path, step)
        self.wake.set()

    def loop(self) -> None:
        while True:
            self.wake.wait()
            self.wake.clear()
            with self.lock:
                job, self.pending = self.pending, None
            if job is None:
                if self.stopping:
                    return
                continue
            path, step = job
            try:
                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                    tar.add(path, arcname=path.name)
                data = buf.getvalue()
                for offset in range(0, len(data), CHUNK):
                    piece = data[offset : offset + CHUNK]
                    final = offset + len(piece) >= len(data)
                    query = f"?offset={offset}&step={step}" + ("&final=1" if final else "")
                    request(
                        "PUT",
                        f"/artifacts/checkpoint.tar.gz{query}",
                        piece,
                        ctype="application/octet-stream",
                        timeout=300,
                        attempts=10,
                    )
                self.shipper.add(
                    f"[pod_runner] checkpoint del paso {step} en el hub ({len(data) / 2**20:.1f} MiB)"
                )
            except Exception as exc:  # noqa: BLE001 — el siguiente checkpoint lo vuelve a intentar
                self.shipper.add(
                    f"[pod_runner] no se pudo subir el checkpoint del paso {step}: {exc}"
                )

    def close(self) -> None:
        self.stopping = True
        self.wake.set()
        self.thread.join(timeout=1800)


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    bundle = request("GET", "/bundle", timeout=900)
    with tarfile.open(fileobj=io.BytesIO(bundle), mode="r:gz") as tar:
        tar.extractall(WORK, filter="data")
    resume = WORK / "resume" / "checkpoint.tar.gz"
    if resume.exists():
        # Reanudar: el checkpoint del trabajo anterior va a out/checkpoints/.
        (WORK / "out" / "checkpoints").mkdir(parents=True, exist_ok=True)
        with tarfile.open(resume, mode="r:gz") as tar:
            tar.extractall(WORK / "out" / "checkpoints", filter="data")
    shipper = Shipper()
    shipper.add(f"[pod_runner] paquete descargado ({len(bundle) / 2**20:.1f} MiB)")
    # El token de Hugging Face no va en el env del pod (RunPod lo guarda y lo
    # muestra): se pide al hub y solo vive en el entorno del proceso hijo.
    child_env = dict(os.environ)
    try:
        secrets = json.loads(request("GET", "/secrets", attempts=5))
    except Exception as exc:  # noqa: BLE001 — sin token se descarga igual, más despacio
        secrets = {}
        shipper.add(f"[pod_runner] sin secretos del hub: {exc}")
    if secrets.get("hf_token"):
        child_env["HF_TOKEN"] = secrets["hf_token"]
        shipper.add("[pod_runner] token de Hugging Face recibido (solo en memoria)")
    del secrets
    proc = subprocess.Popen(
        [sys.executable, "-u", str(WORK / "train.py"), "--job", str(WORK / "job.json")],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=child_env,
    )  # fmt: skip
    assert proc.stdout is not None
    checkpoints = CheckpointUploader(shipper)
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(line, flush=True)
        shipper.add(line)
        if line.startswith("@@ ") and '"checkpoint"' in line:
            try:
                event = json.loads(line[3:])
            except ValueError:
                event = {}
            if event.get("event") == "checkpoint":
                checkpoints.submit(
                    WORK / "out" / str(event.get("path")), int(event.get("step") or 0)
                )
    checkpoints.close()
    code = proc.wait()
    try:
        if code == 0:
            upload(WORK / "out", shipper)
    finally:
        shipper.close()
        request("POST", "/finish", json.dumps({"exit_code": code}).encode())
    return code


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[pod_runner] error: {exc}", flush=True)
        try:
            request(
                "POST",
                "/finish",
                json.dumps({"exit_code": 1, "error": str(exc)[:2000]}).encode(),
                attempts=5,
            )
        except Exception:  # noqa: BLE001
            pass
    # El hub termina el pod al recibir /finish (y su vigilante, si se pierde).
    # No salir: si el contenedor terminara, RunPod lo reiniciaría y repetiría
    # el trabajo (al reiniciar, /bundle responde 409 y no se repite nada).
    while True:
        time.sleep(3600)
