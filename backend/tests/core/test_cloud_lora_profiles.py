"""Medir en un pod un perfil con un LoRA entrenado en el hub."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest


class _Request:
    def __init__(self, body: bytes) -> None:
        self._body = body

    async def body(self) -> bytes:
        return self._body


@pytest.mark.asyncio
async def test_el_nodo_recibe_el_lora_por_trozos(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from ocabra.api.internal import models as models_api
    from ocabra.config import settings

    monkeypatch.setattr(settings, "models_dir", str(tmp_path))
    first = await models_api.upload_lora_chunk(
        "x.gguf", _Request(b"abc"), offset=0, final=False, _user=None
    )
    assert first["size"] == 3 and not (tmp_path / "loras/x.gguf").exists()
    last = await models_api.upload_lora_chunk(
        "x.gguf", _Request(b"def"), offset=3, final=True, _user=None
    )
    assert (tmp_path / "loras/x.gguf").read_bytes() == b"abcdef" and last["path"].endswith(
        "loras/x.gguf"
    )
    for bad in ("../x.gguf", "x.bin", "a/b.gguf"):
        with pytest.raises(HTTPException):
            await models_api.upload_lora_chunk(
                bad, _Request(b"x"), offset=0, final=True, _user=None
            )
    with pytest.raises(HTTPException):  # falta el trozo anterior
        await models_api.upload_lora_chunk(
            "y.gguf", _Request(b"x"), offset=10, final=True, _user=None
        )


class _Resp:
    def __init__(self, status: int, body: dict | None = None) -> None:
        self.status_code = status
        self._body = json.dumps(body or {}).encode()

    async def aread(self) -> bytes:
        return self._body

    async def aclose(self) -> None:
        pass


@pytest.mark.asyncio
async def test_copia_el_perfil_con_su_lora(tmp_path, monkeypatch):
    from ocabra.core.cloud import preload

    lora = tmp_path / "mi-lora.gguf"
    lora.write_bytes(b"z" * 20)
    monkeypatch.setattr(preload, "LORA_CHUNK", 8)
    puts, posts = [], []

    async def proxy_get(peer, path):
        return SimpleNamespace(status_code=404)

    async def proxy_raw(peer, method, path, content, headers):
        puts.append((path, len(content)))
        return _Resp(200, {"path": "/data/models/loras/mi-lora.gguf", "size": 20})

    async def node_json(fm, peer, method, path, body):
        posts.append((method, path, body))

    monkeypatch.setattr(preload, "_node_json", node_json)
    fm = SimpleNamespace(proxy_get=proxy_get, proxy_raw=proxy_raw)
    spec = {
        "profile_id": "gemma4-12b-tools-1200",
        "display_name": "x",
        "load_overrides": {"llama_cpp": {"lora": str(lora)}},
        "request_defaults": {"temperature": 1.0},
        "runtime_preset": {"preset_key": "3090", "context_tokens": 262144, "is_default": True},
    }
    await preload.copy_profile(fm, object(), "llamacpp_mks/gemma4:12b", spec)
    assert puts == [
        ("/ocabra/models/loras/mi-lora.gguf?offset=0", 8),
        ("/ocabra/models/loras/mi-lora.gguf?offset=8", 8),
        ("/ocabra/models/loras/mi-lora.gguf?offset=16&final=true", 4),
    ]
    (method, path, body), (_, preset_path, preset) = posts
    assert path == "/ocabra/models/llamacpp_mks/gemma4:12b/profiles"
    assert body["load_overrides"] == {"llama_cpp": {"lora": "/data/models/loras/mi-lora.gguf"}}
    assert body["request_defaults"] == {"temperature": 1.0} and body["is_default"] is False
    assert (
        preset_path.endswith("/gemma4-12b-tools-1200/runtime-presets")
        and preset["preset_key"] == "3090"
    )
    # La ruta del hub no se toca en la especificación (deepcopy).
    assert spec["load_overrides"]["llama_cpp"]["lora"] == str(lora)


@pytest.mark.asyncio
async def test_benchmarks_copian_los_perfiles_que_no_son_el_de_por_defecto():
    from ocabra.benchmarks.manager import BenchmarkManager

    preset = SimpleNamespace(
        preset_key="3090", label="3090max", context_mode="fixed", context_tokens=262144,
        parallelism=2, kv_cache_dtype="q8", is_default=True,
    )  # fmt: skip
    profiles = {
        "gemma4:12b": SimpleNamespace(
            profile_id="gemma4:12b", is_default=True, load_overrides=None, runtime_presets=[]
        ),
        "gemma4-12b-nothink": SimpleNamespace(
            profile_id="gemma4-12b-nothink", is_default=False, display_name="sin razonar",
            description=None, category="llm", load_overrides=None,
            request_defaults={"reasoning_effort": "off"}, runtime_presets=[preset],
        ),
        "gemma4-12b-tools-1200": SimpleNamespace(
            profile_id="gemma4-12b-tools-1200", is_default=False, display_name="LoRA",
            description="d", category="llm",
            load_overrides={"llama_cpp": {"lora": "/data/models/loras/x.gguf"}},
            request_defaults={"top_k": 64}, runtime_presets=[preset],
        ),
    }  # fmt: skip

    class Registry:
        async def get(self, name):
            return profiles.get(name)

    manager = BenchmarkManager.__new__(BenchmarkManager)
    out = await manager._extra_pod_profiles(
        Registry(),
        {
            "llamacpp_mks/gemma4:12b": [
                "gemma4:12b",
                "gemma4-12b-nothink",
                "gemma4-12b-tools-1200",
            ]
        },
    )
    derived, spec = out["llamacpp_mks/gemma4:12b"]
    assert derived["profile_id"] == "gemma4-12b-nothink" and derived["load_overrides"] == {}
    assert derived["request_defaults"] == {"reasoning_effort": "off"}
    assert spec["profile_id"] == "gemma4-12b-tools-1200"
    assert spec["runtime_preset"]["context_tokens"] == 262144 and spec["request_defaults"] == {
        "top_k": 64
    }
