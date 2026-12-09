"""El entrenador ante un 503 ``background_waiting`` (clave de fondo).

Reintenta sin límite de tiempo con el Retry-After y avisa una sola vez por
espera (``progress.waiting``), con ``waiting: null`` al reanudar.
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
from pathlib import Path

WAKEWORD_DIR = Path(__file__).resolve().parents[2] / "training" / "wakeword"
sys.path.insert(0, str(WAKEWORD_DIR))

import wakeword_voices as wv  # noqa: E402


def _http_error(status: int, body: dict | None, retry_after: str | None = None):
    headers = {"Retry-After": retry_after} if retry_after else {}
    data = json.dumps(body).encode() if body is not None else b""
    return urllib.error.HTTPError(
        "http://api/v1/audio/speech", status, "x", headers, io.BytesIO(data)
    )


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


WAITING = {
    "error": {
        "code": "background_waiting",
        "message": "Interactive traffic",
        "type": "server_error",
    }
}


def test_reconoce_background_waiting_arriba_o_en_detail():
    assert wv.background_waiting_reason(503, json.dumps(WAITING).encode()) == "Interactive traffic"
    nested = {"detail": WAITING}
    assert wv.background_waiting_reason(503, json.dumps(nested).encode()) == "Interactive traffic"
    other = {"error": {"code": "model_maintenance"}}
    assert wv.background_waiting_reason(503, json.dumps(other).encode()) is None
    assert wv.background_waiting_reason(429, json.dumps(WAITING).encode()) is None
    assert wv.background_waiting_reason(503, b"no json") is None


def test_reconoce_un_worker_cuda_envenenado():
    detail = {"detail": "GPU en mal estado, hay que reiniciar el worker: CUDA error"}
    assert "GPU en mal estado" in wv.cuda_worker_restart_reason(503, json.dumps(detail).encode())
    nested = {"detail": {"error": {"message": "CUDA device-side assert triggered"}}}
    assert "device-side assert" in wv.cuda_worker_restart_reason(503, json.dumps(nested).encode())
    assert wv.cuda_worker_restart_reason(500, json.dumps(detail).encode()) is None


def test_espera_sin_limite_y_avisa_una_vez_por_espera(monkeypatch):
    events: list[tuple[str, dict]] = []
    sleeps: list[float] = []
    # Más esperas de las que cabrían en el presupuesto de reintentos normal.
    monkeypatch.setattr(wv, "RETRY_BUDGET_S", 0.0001)
    answers = [_http_error(503, WAITING, "12") for _ in range(5)] + [b"RIFFok"]
    answers += [_http_error(503, WAITING, "3"), b"RIFFok2"]

    def urlopen(req, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Resp(answer)

    monkeypatch.setattr(wv.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(wv.time, "sleep", sleeps.append)
    api = wv.Api("http://api", "sk-x", emit=lambda event, **f: events.append((event, f)))
    api.stage = "clones"
    assert api.speech({"model": "m", "input": "x"}) == b"RIFFok"
    assert sleeps == [12.0] * 5
    assert [e for e, _ in events] == ["progress", "progress"]
    waiting = events[0][1]
    assert waiting["stage"] == "clones"
    assert waiting["waiting"]["reason"] == "Interactive traffic"
    assert isinstance(waiting["waiting"]["since"], float)
    assert events[1][1] == {"stage": "clones", "waiting": None}
    # Una espera nueva vuelve a avisar.
    assert api.speech({"model": "m", "input": "y"}) == b"RIFFok2"
    assert len(events) == 4 and events[2][1]["waiting"] and events[3][1]["waiting"] is None


def test_sin_espera_no_emite_nada_y_los_demas_errores_siguen_igual(monkeypatch):
    events: list = []
    monkeypatch.setattr(wv.time, "sleep", lambda _s: None)
    answers = [_http_error(503, {"error": {"code": "model_load_failed"}}, "1"), b"ok"]

    def urlopen(req, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Resp(answer)

    monkeypatch.setattr(wv.urllib.request, "urlopen", urlopen)
    api = wv.Api("http://api", "sk-x", emit=lambda *a, **k: events.append(a))
    assert api.speech({"model": "m"}) == b"ok"
    assert events == []


def test_por_defecto_imprime_la_linea_de_evento(capsys):
    wv.print_event("progress", stage="filtering", waiting=None)
    line = capsys.readouterr().out.strip()
    assert line.startswith("@@ ")
    assert json.loads(line[3:]) == {"event": "progress", "stage": "filtering", "waiting": None}


def test_la_cola_propia_se_reintenta_sin_avisar(monkeypatch):
    """«Todos los slots ocupados por peticiones de fondo» es la propia cola del
    trabajo: no debe salir en la UI como tráfico de usuarios (07/12)."""
    events: list[tuple[str, dict]] = []
    busy = {
        "error": {
            "code": "background_waiting",
            "type": "server_error",
            "message": "Every slot of 'm' is busy with background requests.",
        }
    }
    answers = [_http_error(503, busy, "10"), _http_error(503, busy, "10"), b"RIFFok"]

    def urlopen(req, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Resp(answer)

    monkeypatch.setattr(wv.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(wv.time, "sleep", lambda s: None)
    api = wv.Api("http://api", "sk-x", emit=lambda event, **f: events.append((event, f)))
    assert api.speech({"model": "m", "input": "x"}) == b"RIFFok"
    assert events == []


def test_cuda_fatal_espera_el_reinicio_sin_bucle_rapido(monkeypatch):
    events: list[tuple[str, dict]] = []
    sleeps: list[float] = []
    poisoned = {"detail": "GPU en mal estado: CUDA device-side assert triggered"}
    answers = [_http_error(503, poisoned, "17"), b"RIFFok"]

    def urlopen(req, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return _Resp(answer)

    monkeypatch.setattr(wv.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(wv.time, "sleep", sleeps.append)
    api = wv.Api("http://api", "sk-x", emit=lambda event, **f: events.append((event, f)))

    assert api.speech({"model": "m", "input": "x"}) == b"RIFFok"
    assert sleeps == [17.0]
    assert events[0][1]["waiting"]["reason"] == "El worker TTS CUDA se está reiniciando"
    assert events[-1][1]["waiting"] is None
