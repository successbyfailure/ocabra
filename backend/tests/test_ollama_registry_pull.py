"""Pulling an Ollama tag straight from the registry (no daemon on cloud nodes)."""

from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from ocabra.registry.ollama_registry import OllamaRegistry

MODEL = b"GGUF" + b"\x01" * 5000
PROJ = b"GGUF" + b"\x02" * 300
CONFIG = b'{"model_format":"gguf"}'


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


MANIFEST = {
    "schemaVersion": 2,
    "config": {"digest": _digest(CONFIG), "size": len(CONFIG)},
    "layers": [
        {
            "mediaType": "application/vnd.ollama.image.model",
            "digest": _digest(MODEL),
            "size": len(MODEL),
        },
        {
            "mediaType": "application/vnd.ollama.image.projector",
            "digest": _digest(PROJ),
            "size": len(PROJ),
        },
    ],
}
BLOBS = {_digest(MODEL): MODEL, _digest(PROJ): PROJ, _digest(CONFIG): CONFIG}


def _registry(corrupt: bool = False, seen: list | None = None):
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if seen is not None:
            seen.append(path)
        assert request.url.host == "registry.ollama.ai"
        if path == "/v2/library/gemma4/manifests/26b":
            return httpx.Response(200, content=json.dumps(MANIFEST).encode())
        if path.startswith("/v2/library/gemma4/blobs/"):
            digest = path.rsplit("/", 1)[1]
            data = BLOBS[digest]
            return httpx.Response(200, content=(b"X" + data[1:]) if corrupt else data)
        return httpx.Response(404)

    return httpx.MockTransport(handler)


async def test_pull_from_registry_writes_ollama_store_layout(tmp_path):
    progress = []
    await OllamaRegistry("http://nowhere").pull_from_registry(
        "gemma4:26b", lambda pct, speed: progress.append(pct), root=tmp_path, transport=_registry()
    )
    manifest = tmp_path / "manifests" / "registry.ollama.ai" / "library" / "gemma4" / "26b"
    assert json.loads(manifest.read_text()) == MANIFEST
    for digest, data in BLOBS.items():
        assert (tmp_path / "blobs" / digest.replace(":", "-")).read_bytes() == data
    assert progress[-1] == 100.0
    assert not list((tmp_path / "blobs").glob("*.partial"))

    # What llama.cpp-on-Ollama-tags reads back resolves to those files.
    from ocabra.core.artifacts import read_ollama_manifest

    layers = read_ollama_manifest("gemma4:26b", tmp_path)
    assert layers["model"] == _digest(MODEL).replace(":", "-")


async def test_existing_blobs_are_not_downloaded_again(tmp_path):
    reg = OllamaRegistry("http://nowhere")
    await reg.pull_from_registry(
        "gemma4:26b", lambda *a: None, root=tmp_path, transport=_registry()
    )
    seen: list[str] = []
    await reg.pull_from_registry(
        "gemma4:26b", lambda *a: None, root=tmp_path, transport=_registry(seen=seen)
    )
    assert seen == ["/v2/library/gemma4/manifests/26b"]


async def test_corrupt_blob_is_rejected(tmp_path):
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        await OllamaRegistry("http://nowhere").pull_from_registry(
            "gemma4:26b", lambda *a: None, root=tmp_path, transport=_registry(corrupt=True)
        )
    assert not list((tmp_path / "blobs").glob("sha256-*[!l]"))  # nothing kept
    assert not (tmp_path / "manifests").exists()


async def test_pull_goes_to_the_registry_even_with_a_daemon(monkeypatch, tmp_path):
    """oCabra downloads Ollama tags itself: Ollama need not be installed."""
    reg = OllamaRegistry("http://ollama:11434")
    called = []

    async def daemon(model_ref, cb):
        called.append("daemon")
        return tmp_path

    async def from_registry(model_ref, cb, **kw):
        called.append("registry")
        return tmp_path

    monkeypatch.setattr(reg, "_pull_via_daemon", daemon)
    monkeypatch.setattr(reg, "pull_from_registry", from_registry)
    await reg.pull("gemma4:26b", lambda *a: None)
    assert called == ["registry"]


@pytest.mark.parametrize("enabled", [True, False])
async def test_daemon_is_only_a_fallback_when_enabled(monkeypatch, tmp_path, enabled):
    from ocabra.registry import ollama_registry as mod

    reg = OllamaRegistry("http://ollama:11434")
    called = []

    async def daemon(model_ref, cb):
        called.append("daemon")
        return tmp_path

    async def broken_registry(model_ref, cb, **kw):
        raise RuntimeError("registry down")

    monkeypatch.setattr(mod.settings, "ollama_enabled", enabled)
    monkeypatch.setattr(reg, "_pull_via_daemon", daemon)
    monkeypatch.setattr(reg, "pull_from_registry", broken_registry)
    if enabled:
        await reg.pull("gemma4:26b", lambda *a: None)
        assert called == ["daemon"]
    else:
        with pytest.raises(RuntimeError, match="registry down"):
            await reg.pull("gemma4:26b", lambda *a: None)
        assert called == []


def test_busqueda_de_ollama_lee_capacidades_tamanos_y_descargas() -> None:
    from ocabra.registry.ollama_registry import parse_search_html

    html = """
<ul><li class="border-t">
  <a href="/library/qwen3" class="group">
    <h2 title="qwen3"><span>qwen3</span></h2>
    <div><span  class="inline-flex items-center rounded-md bg-indigo-50 px-2">tools</span><span  class="inline-flex items-center rounded-md bg-indigo-50 px-2">thinking</span></div>
    <p class="mt-1 line-clamp-2">Qwen3 is the latest &amp; greatest.</p>
    <div><span class="inline-flex" title="45,203,444 downloads"><span>45M</span></span>
    <span  class="inline-flex items-center rounded-md bg-[#ddf4ff] px-2">0.6b</span><span  class="inline-flex items-center rounded-md bg-[#ddf4ff] px-2">30b</span></div>
  </a>
</li>
<li class="border-t"><a href="/library/nomic-embed-text"><p>Embeddings</p>
<span  class="inline-flex items-center rounded-md bg-indigo-50 px-2">embedding</span></a></li></ul>
"""
    first, second = parse_search_html(html)
    assert first.name == "qwen3" and first.pulls == 45_203_444
    assert first.capabilities == ["tools", "thinking"] and first.sizes == ["0.6b", "30b"]
    assert first.description == "Qwen3 is the latest & greatest."
    assert second.name == "nomic-embed-text" and second.capabilities == ["embedding"]


async def test_variants_split_weights_and_vision_projector():
    """Bonsai 2 9B: 3.2 GB on the tags page, but 2.38 GiB of weights + a
    0.58 GiB projector that llama.cpp (Makespace) loads only for images."""
    from ocabra.schemas.registry import OllamaModelVariant

    gib = 1024**3

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/manifests/9b"):
            return httpx.Response(200, json={"layers": [
                {"mediaType": "application/vnd.ollama.image.model", "size": int(2.381 * gib)},
                {"mediaType": "application/vnd.ollama.image.projector", "size": int(0.581 * gib)},
                {"mediaType": "application/vnd.ollama.image.license", "size": 100},
            ]})
        return httpx.Response(404)

    v9 = OllamaModelVariant(name="bonsai-2:9b", tag="9b", size_gb=3.2, parameter_size="9b",
                            quantization=None, context_window=None, modality=None, updated_hint=None)
    gone = OllamaModelVariant(name="bonsai-2:x", tag="x", size_gb=1.0, parameter_size=None,
                              quantization=None, context_window=None, modality=None, updated_hint=None)
    await OllamaRegistry("http://x")._add_layer_sizes(
        "bonsai-2", [v9, gone], transport=httpx.MockTransport(handler)
    )
    assert v9.model_size_gb == pytest.approx(2.381, abs=0.002)
    assert v9.projector_size_gb == pytest.approx(0.581, abs=0.002)
    assert gone.model_size_gb is None  # no manifest: the page's figure stays
