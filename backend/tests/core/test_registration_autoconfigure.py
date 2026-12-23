"""Every way of registering a llama.cpp model ends with its rungs planned (backends#59).

A tester's laptop (6 GB RTX 3060, 0.218.2) registered
``unsloth/gemma-4-E4B-it-qat-GGUF`` and the first load asked for 10,238 MB
until «Configurar automáticamente» was pressed by hand; afterwards it used
about 4.5 GB. Downloads and ``/registry/local/register`` already ran the
automatic setup (``core.auto_setup.auto_configure``); two paths did not:

* ``POST /ocabra/models`` (API): no launch defaults (CPU, 4096 tokens) and no
  rungs;
* a new deployment of an existing model (``core.model_deployments.add_deployment``:
  the panel's «add backend», extra backends of a download, benchmarks): the
  same.

And ``/registry/local/register`` threw away what the setup said (RAM short,
no projection, failure), so a model left with the generic preset said nothing.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from ocabra.api.internal.models import AddModelRequest
from ocabra.api.internal.models import add_model as add_model_endpoint
from ocabra.api.internal.registry import RegisterLocalModelRequest, register_local_model
from ocabra.core import auto_setup
from ocabra.core import model_deployments as md
from ocabra.core.registration_defaults import has_manual_launch_config

WARNING = "«3060 · 128k» necesita 9.0 GB de RAM y ahora hay 4.0 GB libres (de 8 GB)."


def _state(model_id: str = "llamacpp_mks/e4b") -> SimpleNamespace:
    return SimpleNamespace(model_id=model_id, to_dict=lambda: {"model_id": model_id})


def _app_state(*, created: str | None = "e4b") -> SimpleNamespace:
    return SimpleNamespace(
        model_manager=SimpleNamespace(add_model=AsyncMock(return_value=_state())),
        profile_registry=SimpleNamespace(on_model_added=AsyncMock(return_value=created)),
    )


@pytest.fixture
def configure(monkeypatch) -> AsyncMock:
    mock = AsyncMock(return_value=[WARNING])
    monkeypatch.setattr(auto_setup, "auto_configure", mock)
    return mock


# -- which configurations count as «made by hand» --------------------------


def test_only_the_path_of_the_weights_is_not_a_configuration():
    assert not has_manual_launch_config("llamacpp_mks", None)
    assert not has_manual_launch_config("llamacpp_mks", {"llama_cpp": {"model_path": "/m/x.gguf"}})
    assert not has_manual_launch_config(
        "llama_cpp", {"llama_cpp": {"modelPath": "/m/x.gguf", "mmprojPath": "/m/p.gguf"}}
    )
    assert not has_manual_launch_config("llamacpp_mks", {"registry_metadata": {"a": 1}})


@pytest.mark.parametrize(
    "extra",
    [
        {"llama_cpp": {"model_path": "/m/x.gguf", "ctx_size": 8192}},
        {"llama_cpp": {"parallelSlots": 2}},
        {"llama_cpp": {"model_path": "/m/x.gguf", "gpu_layers": 20}},
        {"ctx_size": 8192},  # legacy flat config
    ],
)
def test_any_launch_option_is_a_configuration_made_by_hand(extra):
    assert has_manual_launch_config("llamacpp_mks", extra)


# -- POST /ocabra/models ----------------------------------------------------


@pytest.mark.asyncio
async def test_api_registration_gets_launch_defaults_and_rungs(tmp_path, configure):
    app_state = _app_state()
    body = AddModelRequest(
        model_id="e4b",
        backend_type="llamacpp_mks",
        extra_config={"llama_cpp": {"model_path": str(tmp_path / "e4b.gguf")}},
    )

    out = await add_model_endpoint(body, SimpleNamespace(app=SimpleNamespace(state=app_state)))

    section = app_state.model_manager.add_model.await_args.kwargs["extra_config"]["llama_cpp"]
    # Before: only model_path → CPU only, 4096 tokens.
    assert section["gpu_layers"] == 99
    assert section["cache_type_k"] == "q8_0"
    configure.assert_awaited_once_with(app_state, "llamacpp_mks/e4b")
    assert out["setup_warnings"] == [WARNING]


@pytest.mark.asyncio
async def test_api_registration_made_by_hand_is_stored_as_given(configure):
    app_state = _app_state()
    extra = {"llama_cpp": {"model_path": "/m/e4b.gguf", "ctx_size": 8192, "parallel_slots": 1}}
    body = AddModelRequest(model_id="e4b", backend_type="llamacpp_mks", extra_config=extra)

    out = await add_model_endpoint(body, SimpleNamespace(app=SimpleNamespace(state=app_state)))

    assert app_state.model_manager.add_model.await_args.kwargs["extra_config"] == extra
    configure.assert_not_awaited()
    assert out["setup_warnings"] == []


@pytest.mark.asyncio
async def test_api_registration_of_an_existing_model_does_not_replan_it(configure):
    """``add_model`` returns the stored state for a known id; no profile is
    created, and its presets (maybe tuned by hand) must stay."""
    app_state = _app_state(created=None)
    body = AddModelRequest(model_id="e4b", backend_type="llamacpp_mks")

    await add_model_endpoint(body, SimpleNamespace(app=SimpleNamespace(state=app_state)))

    configure.assert_not_awaited()


# -- /registry/local/register: the warnings reach the caller ----------------


@pytest.mark.asyncio
async def test_local_registration_returns_what_the_setup_said(tmp_path, monkeypatch, configure):
    monkeypatch.setattr("ocabra.api.internal.registry.settings.models_dir", str(tmp_path))
    monkeypatch.setattr("ocabra.api.internal.registry.settings.ollama_shared_models_dir", "")
    gguf = tmp_path / "e4b.gguf"
    gguf.write_bytes(b"x")
    app_state = _app_state()
    app_state.model_manager.get_state = AsyncMock(return_value=None)
    body = RegisterLocalModelRequest(model_ref="e4b", path=str(gguf), backend_type="llamacpp_mks")

    out = await register_local_model(body, SimpleNamespace(app=SimpleNamespace(state=app_state)))

    configure.assert_awaited_once()
    assert out["setup_warnings"] == [WARNING]


# -- a new deployment of an existing model ----------------------------------


class _Rows:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return iter(self._rows)


class _Session:
    def __init__(self, logical, configs):
        self._logical, self._configs = logical, configs

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, _model, _key):
        return self._logical

    async def execute(self, _query):
        return _Rows(self._configs)


@pytest.fixture
def one_llama_deployment(monkeypatch, tmp_path):
    source = SimpleNamespace(
        backend_type="llama_cpp",
        artifact={"kind": "gguf", "source": "hf", "path": str(tmp_path / "e4b.gguf")},
    )
    logical = SimpleNamespace(default_backend="llama_cpp", display_name="Gemma 4 E4B")
    monkeypatch.setattr(
        md.database, "AsyncSessionLocal", lambda: _Session(logical, [source]), raising=False
    )


@pytest.mark.asyncio
async def test_new_llama_deployment_gets_launch_defaults_and_rungs(one_llama_deployment, configure):
    app_state = _app_state(created="e4b-llamacpp-mks")

    out = await md.add_deployment(
        "e4b",
        "llamacpp_mks",
        model_manager=app_state.model_manager,
        profile_registry=app_state.profile_registry,
        app_state=app_state,
    )

    kwargs = app_state.model_manager.add_model.await_args.kwargs
    assert kwargs["model_id"] == "llamacpp_mks/e4b"
    # Before: extra_config None → CPU only, 4096 tokens, generic preset.
    assert kwargs["extra_config"]["llama_cpp"]["gpu_layers"] == 99
    configure.assert_awaited_once_with(app_state, "llamacpp_mks/e4b")
    assert out["setup_warnings"] == [WARNING]


@pytest.mark.asyncio
async def test_new_deployment_with_options_is_left_as_given(one_llama_deployment, configure):
    app_state = _app_state(created="e4b-llamacpp-mks")
    extra = {"llama_cpp": {"ctx_size": 16384}}

    await md.add_deployment(
        "e4b",
        "llamacpp_mks",
        model_manager=app_state.model_manager,
        profile_registry=app_state.profile_registry,
        extra_config=extra,
        app_state=app_state,
    )

    assert app_state.model_manager.add_model.await_args.kwargs["extra_config"] == extra
    configure.assert_not_awaited()
