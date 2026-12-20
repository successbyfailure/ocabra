"""«Mi servidor, mis reglas» (core/federation_rules.py)."""

from __future__ import annotations

import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from ocabra.core import federation_rules as fr


def _peer(mode="rules", rules=None, peer_id="p1", name="vecino"):
    return SimpleNamespace(mode=mode, rules=rules, peer_id=peer_id, name=name)


def _fm(defaults=None, loaded=(), canonical=None):
    async def get_state(mid):
        return SimpleNamespace(model_id=mid, status="loaded" if mid in loaded else "configured")

    async def list_states():
        return []

    async def registry_get(name):
        return SimpleNamespace(base_model_id=(canonical or {}).get(name)) if canonical else None

    async def resolve_alias(name):
        return None

    return SimpleNamespace(
        default_rules=defaults or {},
        model_manager=SimpleNamespace(get_state=get_state, list_states=list_states),
        profile_registry=SimpleNamespace(get=registry_get, resolve_alias=resolve_alias),
    )


@pytest.fixture(autouse=True)
def _fresh_usage():
    fr._usage.clear()
    yield
    fr._usage.clear()


def test_swarm_means_everything_allowed():
    assert fr.effective_rules(_peer(mode="swarm"), {"allow_loads": False}) == fr.ALL_ALLOWED
    assert fr.effective_rules(_peer(mode="manual"), {}) == fr.ALL_ALLOWED


def test_rules_mode_layers_base_node_and_peer():
    rules = fr.effective_rules(
        _peer(rules={"allow_admin": True}), {"max_requests_per_hour": 10, "local_first": False}
    )
    assert rules.allow_admin is True  # peer adjustment
    assert rules.max_requests_per_hour == 10 and rules.local_first is False  # node
    assert rules.allow_downloads is False and rules.allow_evict is False  # base


def test_clean_rules():
    out = fr.clean_rules(
        {"max_requests_per_hour": "0", "hours": [22, 32], "offered_models": ["a", " "], "x": 1}
    )
    assert out == {"max_requests_per_hour": None, "hours": [22, 8], "offered_models": ["a"]}


@pytest.mark.parametrize(
    "hours, hour, ok",
    [
        (None, 3, True),
        ([9, 18], 10, True),
        ([9, 18], 20, False),
        ([22, 8], 23, True),
        ([22, 8], 3, True),
        ([22, 8], 12, False),
    ],
)
def test_within_hours(hours, hour, ok):
    assert fr.within_hours(hours, datetime(2026, 11, 16, hour)) is ok


async def test_swarm_peer_is_never_gated():
    assert await fr.gate(_fm(), _peer(mode="swarm"), "POST", "/ocabra/config", b"") is None


async def test_rules_mode_peer_without_permissions_gets_no_panel():
    fm, peer = _fm(), _peer()
    status, body = await fr.gate(fm, peer, "GET", "/ocabra/models", b"")
    assert status == 403 and body["error"]["code"] == "panel_not_allowed"
    status, body = await fr.gate(fm, peer, "POST", "/ocabra/models/x/load", b"")
    assert status == 403 and body["error"]["code"] == "models_not_allowed"
    status, _ = await fr.gate(fm, peer, "POST", "/ocabra/downloads", b"{}")
    assert status == 403
    status, _ = await fr.gate(fm, peer, "POST", "/ocabra/backends/diffusers/install", b"")
    assert status == 403
    # The heartbeat is federation itself, never a panel request.
    assert await fr.gate(fm, peer, "GET", "/ocabra/federation/heartbeat", b"") is None


async def test_legacy_allow_downloads_still_lets_downloads_through():
    fm, peer = _fm(), _peer(rules={"allow_downloads": True, "allow_remote_diagnostics": True})
    assert await fr.gate(fm, peer, "POST", "/ocabra/downloads", b"{}") is None
    assert await fr.gate(fm, peer, "POST", "/ocabra/backends/vllm/install", b"") is None
    status, _ = await fr.gate(fm, peer, "PATCH", "/ocabra/models/x", b"{}")
    assert status == 403


@pytest.mark.parametrize(
    ("grant", "method", "path", "allowed"),
    [
        ("allow_remote_models", "POST", "/ocabra/downloads", True),
        ("allow_remote_models", "PATCH", "/ocabra/models/llamacpp_mks%2Fx", True),
        ("allow_remote_models", "POST", "/ocabra/profiles/p/presets", True),
        ("allow_remote_models", "PATCH", "/ocabra/config", False),
        ("allow_remote_system", "PATCH", "/ocabra/config", True),
        ("allow_remote_system", "POST", "/ocabra/backends/vllm/install", True),
        ("allow_remote_system", "POST", "/ocabra/system/update/apply", True),
        ("allow_remote_system", "DELETE", "/ocabra/models/x", False),
        ("allow_remote_diagnostics", "GET", "/ocabra/backends/vllm/logs", True),
        ("allow_remote_diagnostics", "GET", "/ocabra/stats/recent", True),
        ("allow_remote_diagnostics", "POST", "/ocabra/models/x/smoke-test", True),
        ("allow_remote_diagnostics", "POST", "/ocabra/models/x/load", False),
        ("allow_remote_diagnostics", "PATCH", "/ocabra/config", False),
        # The EventSource alias of an install is a GET that changes the node.
        ("allow_remote_diagnostics", "GET", "/ocabra/backends/llama_cpp/install", False),
        ("allow_remote_diagnostics", "GET", "/ocabra/diagnostics/gpu", True),
        ("allow_remote_system", "GET", "/ocabra/backends/llama_cpp/install?flavor=rocm", True),
    ],
)
async def test_each_permission_opens_its_part(grant, method, path, allowed):
    fm, peer = _fm(), _peer(rules={grant: True})
    result = await fr.gate(fm, peer, method, path, b"")
    assert (result is None) is allowed, result


def test_swarm_peers_get_everything_unless_narrowed():
    swarm = SimpleNamespace(mode="swarm", rules=None)
    assert fr.effective_rules(swarm, {}) == fr.ALL_ALLOWED
    narrowed = SimpleNamespace(mode="swarm", rules={"allow_remote_system": False, "hours": [1, 2]})
    rules = fr.effective_rules(narrowed, {})
    assert rules.allow_remote_models and rules.allow_remote_diagnostics
    assert not rules.allow_remote_system
    assert rules.hours is None  # only the panel permissions narrow a swarm peer


async def test_a_narrowed_swarm_peer_is_really_refused():
    fm = _fm()
    peer = _peer(mode="swarm", rules={"allow_remote_system": False})
    status, body = await fr.gate(fm, peer, "PATCH", "/ocabra/config", b"{}")
    assert status == 403 and body["error"]["code"] == "system_not_allowed"
    assert await fr.gate(fm, peer, "POST", "/ocabra/downloads", b"{}") is None
    no_models = _peer(mode="swarm", rules={"allow_remote_models": False})
    status, _ = await fr.gate(fm, no_models, "POST", "/ocabra/downloads", b"{}")
    assert status == 403


async def test_hourly_quota_is_a_503_so_the_peer_falls_back():
    fm, peer = _fm(), _peer(rules={"max_requests_per_hour": 2})
    body = json.dumps({"model": "m"}).encode()
    assert await fr.gate(fm, peer, "POST", "/v1/chat/completions", body) is None
    assert await fr.gate(fm, peer, "POST", "/v1/chat/completions", body) is None
    status, out = await fr.gate(fm, peer, "POST", "/v1/chat/completions", body)
    assert status == 503 and out["error"]["code"] == "hourly_quota"
    assert fr.requests_last_hour("p1") == 2  # refused ones don't count


async def test_energy_quota(monkeypatch):
    async def spent(fm, peer, **kw):
        return 12.5

    monkeypatch.setattr(fr, "energy_this_month", spent)
    status, out = await fr.gate(
        _fm(), _peer(rules={"max_wh_per_month": 10}), "POST", "/v1/embeddings", b"{}"
    )
    assert status == 503 and out["error"]["code"] == "energy_quota"


async def test_offered_models_by_public_name_or_id():
    fm = _fm(canonical={"gemma4:26b": "llamacpp_mks/gemma4:26b"})
    peer = _peer(rules={"offered_models": ["llamacpp_mks/gemma4:26b"]})
    ok = json.dumps({"model": "gemma4:26b"}).encode()
    other = json.dumps({"model": "qwen3:8b"}).encode()
    assert await fr.gate(fm, peer, "POST", "/v1/chat/completions", ok) is None
    status, out = await fr.gate(fm, peer, "POST", "/v1/chat/completions", other)
    assert status == 404 and out["error"]["code"] == "model_not_offered"


async def test_only_what_is_warm():
    peer = _peer(rules={"allow_loads": False})
    body = json.dumps({"model": "m"}).encode()
    status, out = await fr.gate(_fm(loaded=()), peer, "POST", "/v1/chat/completions", body)
    assert status == 503 and out["error"]["code"] == "model_not_warm"
    assert await fr.gate(_fm(loaded=("m",)), peer, "POST", "/v1/chat/completions", body) is None


async def test_outside_hours(monkeypatch):
    monkeypatch.setattr(fr, "within_hours", lambda hours, now=None: False)
    status, out = await fr.gate(_fm(), _peer(rules={"hours": [22, 8]}), "POST", "/v1/x", b"{}")
    assert status == 503 and out["error"]["code"] == "outside_hours"


def test_me_first_gives_peer_requests_the_batch_class():
    from ocabra.api.openai._deps import is_batch_origin_request

    rules = fr.PeerRules(local_first=True)
    request = SimpleNamespace(state=SimpleNamespace(federation_rules=rules), headers={})
    assert is_batch_origin_request(request) is True
    plain = SimpleNamespace(state=SimpleNamespace(), headers={})
    assert is_batch_origin_request(plain) is False


def test_a_panel_permission_opens_the_api_to_a_rules_peer():
    """«rules» peers join with inference access; a remote-panel permission has
    to open /ocabra to them or it would never apply."""
    from ocabra.core.federation import FederationManager

    fm = object.__new__(FederationManager)
    fm._local_client = object()
    fm._node_id = "n"
    fm.default_rules = {}
    peer = SimpleNamespace(
        mode="rules", rules={}, local_access_level="inference", local_api_key="k", enabled=True
    )
    server = fm.local_server_for(peer)
    assert server.access_level() == "inference"
    peer.rules = {"allow_remote_diagnostics": True}
    assert server.access_level() == "full"
    manual = SimpleNamespace(
        mode="manual", rules={}, local_access_level="inference", local_api_key="k", enabled=True
    )
    assert fm.local_server_for(manual).access_level() == "inference"


def test_panel_access_on_the_hub_follows_what_the_node_grants():
    from ocabra.api.internal.federation import panel_access

    swarm = SimpleNamespace(their_rules=None, access_level="full")
    assert panel_access(swarm) == {
        "view": True,
        "models": True,
        "system": True,
        "diagnostics": True,
    }
    manual = SimpleNamespace(their_rules=None, access_level="inference")
    assert panel_access(manual)["view"] is False
    diag = SimpleNamespace(
        access_level="inference",
        their_rules={
            "allow_admin": False,
            "allow_remote_models": False,
            "allow_remote_system": False,
            "allow_remote_diagnostics": True,
        },
    )
    assert panel_access(diag) == {
        "view": True,
        "models": False,
        "system": False,
        "diagnostics": True,
    }
    old_node = SimpleNamespace(access_level="full", their_rules={"allow_admin": True})
    assert panel_access(old_node)["system"] is True
