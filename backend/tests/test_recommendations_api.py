"""GET/POST /ocabra/recommendations (backends#48): permissions and shape."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ocabra.api._deps_auth import UserContext, get_current_user
from ocabra.core import model_recommendations as recs
from ocabra.core.model_recommendations import GpuInfo, Hardware

AMD_8 = Hardware(
    vendor="amd",
    gpus=[GpuInfo(index=0, name="AMD Radeon RX 6650 XT", total_mb=8176, budget_mb=7300)],
    ram_total_mb=23900,
    ram_available_mb=20000,
    cpu_cores=6,
    disk_free_mb=200_000,
)


def _client(role: str, monkeypatch) -> tuple[TestClient, MagicMock]:
    from ocabra.api.internal.recommendations import router

    app = FastAPI()
    app.include_router(router, prefix="/ocabra")
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id="u1", username="ana", role=role
    )
    app.state.model_manager = SimpleNamespace(list_states=AsyncMock(return_value=[]))
    app.state.backend_installer = None
    runner = MagicMock()
    runner.list_runs.return_value = []
    runner.start.side_effect = lambda row: {
        "recommendationId": row.id,
        "modelId": recs.row_model_id(row),
        "modelKey": row.model.model_key,
        "status": "running",
        "steps": [],
        "startedAt": "2026-12-23T10:00:00Z",
    }
    app.state.recommendation_installer = runner
    monkeypatch.setattr(recs, "read_hardware", AsyncMock(return_value=AMD_8))
    return TestClient(app), runner


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/ocabra/recommendations"),
        ("get", "/ocabra/recommendations/installs"),
        ("post", "/ocabra/recommendations/gemma-4-e4b-it-qat-ud-q4kxl--llamacpp/install"),
    ],
)
def test_un_usuario_normal_no_puede(method, path, monkeypatch) -> None:
    client, runner = _client("user", monkeypatch)
    assert getattr(client, method)(path).status_code == 403
    runner.start.assert_not_called()


def test_lista_en_camel_case_con_hardware_y_excluidas(monkeypatch) -> None:
    client, _ = _client("model_manager", monkeypatch)
    body = client.get("/ocabra/recommendations").json()
    assert body["hardware"]["vendor"] == "amd"
    assert body["hardware"]["gpus"][0]["budgetMb"] == 7300
    first = body["recommendations"][0]
    assert first["id"] == "qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata"
    assert first["expected"]["generationTps"] == {"min": 35.5, "max": 35.5}
    assert first["expected"]["machineGpu"] == "Radeon RX 6650 XT 8 GB"
    assert first["alsoNeeds"][0]["flavor"] == "vulkan"
    assert first["modelId"] == "rustingstrata/qwen4-35b-a3b-gsq-rco-q3_k_xl"
    assert {r["id"] for r in body["excluded"]} >= {"qwen4-35b-a3b-q4km--llamacpp-cuda"}


def test_instalar_lanza_la_cadena(monkeypatch) -> None:
    client, runner = _client("model_manager", monkeypatch)
    resp = client.post("/ocabra/recommendations/qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata/install")
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "running"
    runner.start.assert_called_once()


def test_instalar_lo_que_no_cabe_da_409_con_el_motivo(monkeypatch) -> None:
    client, runner = _client("model_manager", monkeypatch)
    resp = client.post("/ocabra/recommendations/qwen4-35b-a3b-q4km--llamacpp-cuda/install")
    assert resp.status_code == 409
    assert "NVIDIA" in resp.json()["detail"]
    runner.start.assert_not_called()


def test_instalar_una_que_no_existe_da_404(monkeypatch) -> None:
    client, _ = _client("model_manager", monkeypatch)
    assert client.post("/ocabra/recommendations/nada/install").status_code == 404
