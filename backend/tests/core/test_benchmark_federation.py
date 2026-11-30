"""Benchmarks medidos en un nodo de la federación (el runner sigue en el hub)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from ocabra.benchmarks.manager import BenchmarkManager, node_base_url
from ocabra.core.federation import (
    FederationHopMiddleware,
    federation_request_info,
    strip_node_prefix,
)

# ── /_node/<nodo>/... ──────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("path", "target", "node"),
    [
        ("/_node/Mapache/v1/chat/completions", "/v1/chat/completions", "Mapache"),
        ("/_node/Pod%20GPU/v1/embeddings", "/v1/embeddings", "Pod GPU"),
        ("/_node/Mapache/api/chat", "/api/chat", "Mapache"),
        ("/_node/Mapache/version", "/version", "Mapache"),
    ],
)
def test_el_prefijo_de_nodo_se_quita_y_fuerza_el_nodo(path, target, node):
    scope, forced = strip_node_prefix({"type": "http", "path": path, "raw_path": path.encode()})
    assert scope["path"] == target and scope["raw_path"] == target.encode()
    assert forced == node


@pytest.mark.parametrize(
    "path",
    [
        "/_node/Mapache/ocabra/users",  # nada de la API de administración
        "/_node/Mapache",
        "/_node/<script>/v1/models",
        "/v1/chat/completions",
    ],
)
def test_fuera_de_la_api_de_inferencia_no_se_toca(path):
    scope = {"type": "http", "path": path}
    out, forced = strip_node_prefix(scope)
    assert out is scope and forced is None


@pytest.mark.asyncio
async def test_el_middleware_reescribe_la_ruta_y_manda_el_prefijo_sobre_la_cabecera():
    seen = {}

    async def app(scope, receive, send):
        seen["path"] = scope["path"]
        seen["info"] = dict(federation_request_info.get() or {})

    middleware = FederationHopMiddleware(app)
    await middleware(
        {
            "type": "http",
            "path": "/_node/Mapache/v1/models",
            "raw_path": b"/_node/Mapache/v1/models",
            "headers": [
                (b"x-ocabra-node", b"otro"),
                (b"x-ocabra-benchmark-target", b"qwen3-embedding:4b"),
            ],
        },
        None,
        None,
    )
    assert seen["path"] == "/v1/models"
    assert seen["info"]["force_node"] == "Mapache"
    assert seen["info"]["benchmark_target"] == "qwen3-embedding:4b"


def test_la_url_base_del_runner_lleva_el_nodo():
    assert node_base_url("http://127.0.0.1:8000", None) == (
        "http://127.0.0.1:8000/_node/local"
    )
    assert node_base_url("http://127.0.0.1:8000/", "Pod GPU") == (
        "http://127.0.0.1:8000/_node/Pod%20GPU"
    )


# ── Verificaciones del gestor ──────────────────────────────────────────


def test_una_medida_servida_en_otro_nodo_se_detecta():
    env = {"hardware": {"nodes": ["local", "Mapache"]}}
    assert BenchmarkManager._served_elsewhere(env, "mapache") == ["local"]
    assert BenchmarkManager._served_elsewhere({"hardware": {"nodes": ["Mapache"]}}, "Mapache") == []
    # Sin nodo pedido se mantiene el reparto normal de la federación.
    assert BenchmarkManager._served_elsewhere(env, None) == []
    # Sin peticiones del modelo medido tampoco vale.
    assert BenchmarkManager._served_elsewhere({"hardware": {"nodes": []}}, "Mapache")


def _manager_with_peer(payload):
    peer = SimpleNamespace(name="Mapache", peer_id="p1", online=True, gpus=[])
    response = MagicMock(status_code=200)
    response.aread = AsyncMock(return_value=json.dumps(payload).encode())
    response.aclose = AsyncMock()
    federation = MagicMock()
    federation.get_all_peers.return_value = [peer]
    federation.proxy_raw = AsyncMock(return_value=response)
    manager = BenchmarkManager.__new__(BenchmarkManager)
    manager._app = SimpleNamespace(state=SimpleNamespace(federation_manager=federation))
    return manager


@pytest.mark.asyncio
async def test_el_trafico_propio_del_nodo_cuenta_y_el_que_le_mandamos_no():
    start = datetime(2026, 11, 24, 10, 0, tzinfo=UTC)
    rows = [
        # Del propio nodo, durante la medida: ajeno.
        {"id": "a", "modelId": "m", "startedAt": (start + timedelta(seconds=30)).isoformat(),
         "durationMs": 1000, "inboundFrom": None},
        # Llegó por la federación (desde el hub): no se cuenta aquí.
        {"id": "b", "modelId": "m", "startedAt": (start + timedelta(seconds=40)).isoformat(),
         "durationMs": 1000, "inboundFrom": "MakeSpace"},
        # Del nodo pero antes de empezar.
        {"id": "c", "modelId": "m", "startedAt": (start - timedelta(hours=1)).isoformat(),
         "durationMs": 1000, "inboundFrom": None},
    ]  # fmt: skip
    manager = _manager_with_peer({"requests": rows})
    external, verified = await manager._node_local_requests(
        "Mapache", start, start + timedelta(minutes=5)
    )
    assert verified is True
    assert [item["requestId"] for item in external] == ["Mapache:a"]


@pytest.mark.asyncio
async def test_si_no_se_puede_leer_el_nodo_queda_sin_comprobar():
    manager = _manager_with_peer({"detail": "Forbidden"})
    external, verified = await manager._node_local_requests(
        "Mapache", datetime.now(UTC), datetime.now(UTC)
    )
    assert external == [] and verified is False


# ── API ────────────────────────────────────────────────────────────────


def test_el_nodo_se_valida_contra_los_peers():
    from ocabra.api.internal.benchmarks import _canonical_node

    peers = [SimpleNamespace(name="Mapache", peer_id="p1", enabled=True)]
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(federation_manager=MagicMock(get_all_peers=lambda: peers))
        )
    )
    assert _canonical_node(request, "mapache") == "Mapache"
    assert _canonical_node(request, None) is None
    with pytest.raises(HTTPException) as err:
        _canonical_node(request, "nadie")
    assert err.value.status_code == 400


# ── Entorno de un intento remoto: lo que dice el propio nodo ──────────────


@pytest.mark.asyncio
async def test_el_backend_y_las_gpu_salen_de_las_filas_del_nodo():
    start = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
    rows = [
        # Llegó desde el hub para el modelo medido: cuenta.
        {"modelId": "m", "requestedModel": "m", "startedAt": (start + timedelta(seconds=5)).isoformat(),
         "durationMs": 100, "inboundFrom": "MakeSpace", "backendType": "llamacpp_mks",
         "runtimeTelemetry": {"gpu_indices": [1]}},
        # Del propio nodo (no por federación): no describe la medida.
        {"modelId": "m", "startedAt": (start + timedelta(seconds=6)).isoformat(),
         "durationMs": 100, "inboundFrom": None, "backendType": "ollama",
         "runtimeTelemetry": {"gpu_indices": [0]}},
        # Otro modelo (auxiliar de la suite): tampoco.
        {"modelId": "reranker", "startedAt": (start + timedelta(seconds=7)).isoformat(),
         "durationMs": 100, "inboundFrom": "MakeSpace", "backendType": "sentence_transformers"},
    ]  # fmt: skip
    manager = _manager_with_peer({"requests": rows})
    gpus = {1: SimpleNamespace(name="RTX 4090", total_vram_mb=24564)}
    served = await manager._node_served("Mapache", "m", start, start + timedelta(minutes=1), gpus)
    assert served == {
        "rows": 1,
        "backends": ["llamacpp_mks"],
        "gpus": [{"index": 1, "name": "RTX 4090", "totalVramMb": 24564}],
    }


@pytest.mark.asyncio
async def test_las_versiones_de_backend_son_las_del_nodo():
    manager = _manager_with_peer(
        [{"backend_type": "llamacpp_mks", "installed_version": "b7000", "oci_digest": "sha256:x",
          "packages": {"llama-cpp": "b7000"}, "install_source": "oci"}]
    )  # fmt: skip
    versions = await manager._node_backend_versions("Mapache", ["llamacpp_mks", "vllm"])
    assert versions[0]["installedVersion"] == "b7000" and versions[0]["node"] == "Mapache"
    assert versions[0]["verified"] is True and versions[0]["installSource"] == "oci"
    assert versions[1]["installedVersion"] is None and versions[1]["verified"] is False


@pytest.mark.asyncio
async def test_los_detalles_del_nodo_llevan_cuda_y_version():
    manager = _manager_with_peer({"status": "ok", "version": "0.138.0"})
    peer = manager._app.state.federation_manager.get_all_peers()[0]
    peer.cuda = {"ok": True, "driver_cuda": "13.0", "devices": 1}
    details = await manager._node_details("Mapache")
    assert details["cuda"] == {"ok": True, "driver_cuda": "13.0", "devices": 1}
    assert details["ocabraAtEnd"] == "0.138.0"
    assert details["cloud"] is None  # no es un pod (peer_id no es un UUID de cloud)


@pytest.mark.asyncio
async def test_las_consultas_al_nodo_respetan_el_tope_del_endpoint():
    """/ocabra/stats/recent admite limit ≤ 200: pedir más da 422 y deja el intento sin datos."""
    from ocabra.api.internal.stats import router as stats_router

    route = next(item for item in stats_router.routes if item.path.endswith("/stats/recent"))
    limit = next(param for param in route.dependant.query_params if param.name == "limit")
    cap = next(meta.le for meta in limit.field_info.metadata if hasattr(meta, "le"))
    manager = _manager_with_peer({"requests": []})
    await manager._node_served("Mapache", "m", datetime.now(UTC), datetime.now(UTC), {})
    await manager._node_local_requests("Mapache", datetime.now(UTC), datetime.now(UTC))
    for call in manager._app.state.federation_manager.proxy_raw.await_args_list:
        path = call.args[2]
        if "stats/recent" in path:
            assert int(path.split("limit=")[1]) <= cap


@pytest.mark.asyncio
async def test_un_nodo_de_una_sola_gpu_sin_indices_usa_esa_gpu():
    start = datetime(2026, 11, 26, 10, 0, tzinfo=UTC)
    rows = [
        {"modelId": "m", "requestedModel": "m", "startedAt": (start + timedelta(seconds=5)).isoformat(),
         "durationMs": 100, "inboundFrom": "MakeSpace", "backendType": "llamacpp_mks",
         "runtimeTelemetry": {"prefill_ms": 30}},
    ]  # fmt: skip
    manager = _manager_with_peer({"requests": rows})
    one = {0: SimpleNamespace(name="GTX 1660", total_vram_mb=6144)}
    served = await manager._node_served("Mapache", "m", start, start + timedelta(minutes=1), one)
    assert served["gpus"] == [
        {"index": 0, "name": "GTX 1660", "totalVramMb": 6144, "inferred": True}
    ]
    two = {0: one[0], 1: SimpleNamespace(name="RTX 3090", total_vram_mb=24576)}
    served = await manager._node_served("Mapache", "m", start, start + timedelta(minutes=1), two)
    assert served["gpus"] == []
