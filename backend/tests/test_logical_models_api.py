"""``/ocabra/logical-models``: vista por modelo con sus despliegues (un backend cada uno).

Sin Postgres: la sesión de BD se sustituye por una en memoria que entiende las
tres consultas del router (``get`` de un modelo, ``select`` de todos los
modelos y ``select`` de los despliegues de uno). Las operaciones de
``core.model_deployments`` se simulan para comprobar qué se les pasa y cómo se
traducen sus errores a códigos HTTP. Al final, un test con la BD de pruebas
real recorre lista, detalle y cambio de nombre.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ocabra.api._deps_auth import UserContext, get_current_user
from ocabra.api.internal import logical_models as lm
from ocabra.core import model_deployments as md
from ocabra.core.backend_installer import BackendInstallStatus
from ocabra.db.model_config import LogicalModel, ModelConfig
from tests.conftest import requires_db

KEY = "zz-logical:7b"


# ── BD en memoria ──────────────────────────────────────────────────────────


class _Scalars:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)

    def all(self):
        return list(self._rows)


class _Result:
    def __init__(self, rows):
        self._rows = rows

    def scalars(self):
        return _Scalars(self._rows)


class _FakeSession:
    def __init__(self, store: _Store):
        self._store = store

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, entity, key):
        assert entity is LogicalModel
        return self._store.models.get(key)

    async def execute(self, stmt):
        entity = stmt.column_descriptions[0]["entity"]
        if entity is LogicalModel:
            return _Result(sorted(self._store.models.values(), key=lambda m: m.model_key))
        assert entity is ModelConfig
        rows = list(self._store.configs)
        if stmt.whereclause is not None:
            wanted = stmt.whereclause.right.value
            rows = [c for c in rows if c.model_key == wanted]
        return _Result(rows)

    async def commit(self):
        self._store.commits += 1


class _Store:
    def __init__(self):
        self.models: dict[str, LogicalModel] = {}
        self.configs: list[ModelConfig] = []
        self.commits = 0

    def factory(self):
        return _FakeSession(self)


def _config(backend: str, *, key: str = KEY, artifact: dict | None = None, **kw) -> ModelConfig:
    return ModelConfig(
        model_id=f"{backend}/{key}",
        model_key=key,
        backend_type=backend,
        artifact=artifact,
        load_policy=kw.get("load_policy", "on_demand"),
        pin_permanent=kw.get("pin_permanent", False),
        preferred_gpu=kw.get("preferred_gpu"),
    )


@pytest.fixture
def store():
    s = _Store()
    s.models[KEY] = LogicalModel(model_key=KEY, display_name="Zeta 7B", default_backend="vllm")
    s.configs = [
        _config("sglang", artifact={"kind": "hf_repo", "source": "hf", "ref": "Org/Zeta-7B"}),
        _config(
            "vllm",
            artifact={
                "kind": "hf_repo",
                "source": "hf",
                "ref": "Org/Zeta-7B",
                "draft": {"ref": "Org/Zeta-draft"},
                "path": "/models/no-se-expone",
            },
            load_policy="pin",
            pin_permanent=True,
            preferred_gpu=1,
        ),
    ]
    with patch("ocabra.database.AsyncSessionLocal", s.factory):
        yield s


# ── App ────────────────────────────────────────────────────────────────────


def _profile(pid, base, *, backend=None, category="llm"):
    return SimpleNamespace(profile_id=pid, base_model_id=base, backend=backend, category=category)


def _app(role: str = "model_manager", *, installed: set[str] | None = None, ready: bool = True):
    app = FastAPI()
    app.include_router(lm.router, prefix="/ocabra")
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id="u", username="m", role=role
    )
    if ready:
        mm = MagicMock()
        statuses = {f"vllm/{KEY}": "loaded", f"sglang/{KEY}": "configured"}
        mm.get_state = AsyncMock(
            side_effect=lambda mid: (
                SimpleNamespace(status=SimpleNamespace(value=statuses[mid]))
                if mid in statuses
                else None
            )
        )
        pr = MagicMock()
        pr.list_all = AsyncMock(
            return_value=[
                _profile(KEY, f"vllm/{KEY}", category="llm"),
                _profile(f"{KEY}-fast", f"vllm/{KEY}"),
                _profile(f"sglang/{KEY}", f"sglang/{KEY}", backend="sglang"),
                _profile("otro:1b", "vllm/otro:1b"),
            ]
        )
        app.state.model_manager = mm
        app.state.profile_registry = pr
    if installed is not None:
        installer = MagicMock()
        installer.list_states.return_value = [
            SimpleNamespace(backend_type=b, install_status=BackendInstallStatus.INSTALLED)
            for b in installed
        ] + [
            SimpleNamespace(
                backend_type="sglang", install_status=BackendInstallStatus.NOT_INSTALLED
            )
        ]
        app.state.backend_installer = installer
    return app


def _client(**kw) -> TestClient:
    return TestClient(app=_app(**kw))


# ── Lectura ────────────────────────────────────────────────────────────────


def test_detalle_pone_primero_el_backend_por_defecto_y_marca_su_estado(store) -> None:
    resp = _client(installed={"vllm"}).get(f"/ocabra/logical-models/{KEY}")

    assert resp.status_code == 200
    body = resp.json()
    assert body["modelKey"] == KEY
    assert body["displayName"] == "Zeta 7B"
    assert body["defaultBackend"] == "vllm"
    assert body["category"] == "llm"
    first, second = body["deployments"]
    assert first == {
        "modelId": f"vllm/{KEY}",
        "backend": "vllm",
        "isDefault": True,
        "installed": True,
        "status": "loaded",
        "loadPolicy": "pin",
        "pinPermanent": True,
        "preferredGpu": 1,
        # Solo lo que identifica el fichero; la ruta local no sale.
        "artifact": {"kind": "hf_repo", "source": "hf", "ref": "Org/Zeta-7B", "draft": True},
        "profiles": [KEY, f"{KEY}-fast"],
    }
    assert second["backend"] == "sglang"
    assert second["isDefault"] is False
    assert second["installed"] is False  # el instalador dice que no está
    assert second["status"] == "configured"
    assert second["profiles"] == [f"sglang/{KEY}"]
    # Perfiles públicos (sin backend) frente a variantes ocultas fijadas a uno.
    assert body["publicProfiles"] == [KEY, f"{KEY}-fast"]
    assert body["hiddenProfiles"] == [f"sglang/{KEY}"]


def test_backends_compatibles_marcan_los_ya_desplegados(store) -> None:
    store.configs = [c for c in store.configs if c.backend_type == "vllm"]

    resp = _client().get(f"/ocabra/logical-models/{KEY}/compatibility")

    assert resp.status_code == 200
    by_backend = {e["backend"]: e for e in resp.json()}
    assert list(by_backend) == ["vllm", "sglang"]
    assert by_backend["vllm"]["deployed"] is True
    assert by_backend["sglang"]["deployed"] is False


def test_sin_instalador_todos_los_despliegues_cuentan_como_instalados(store) -> None:
    body = _client().get(f"/ocabra/logical-models/{KEY}").json()
    assert {d["installed"] for d in body["deployments"]} == {True}


def test_lista_un_modelo_por_clave_con_sus_despliegues(store) -> None:
    store.models["aa-otro:1b"] = LogicalModel(model_key="aa-otro:1b", default_backend="ollama")

    resp = _client().get("/ocabra/logical-models")

    assert resp.status_code == 200
    body = resp.json()
    assert [m["modelKey"] for m in body] == ["aa-otro:1b", KEY]
    # Un modelo sin despliegues sale vacío, sin backends compatibles.
    assert body[0]["deployments"] == []
    assert body[0]["compatibleBackends"] == []
    assert {d["backend"] for d in body[1]["deployments"]} == {"vllm", "sglang"}


def test_modelo_desconocido_da_404(store) -> None:
    client = _client()
    for path in ("nope:1b", "nope:1b/compatibility"):
        resp = client.get(f"/ocabra/logical-models/{path}")
        assert resp.status_code == 404, path
        assert "nope:1b" in resp.json()["detail"]


def test_clave_con_barra_se_resuelve_entera(store) -> None:
    key = "org/zeta:7b"
    store.models[key] = LogicalModel(model_key=key, default_backend="vllm")
    store.configs.append(_config("vllm", key=key, artifact={"kind": "hf_repo", "ref": "org/zeta"}))

    body = _client().get(f"/ocabra/logical-models/{key}").json()

    assert body["modelKey"] == key
    assert [d["modelId"] for d in body["deployments"]] == [f"vllm/{key}"]


# ── Permisos y disponibilidad ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("method", "path", "json"),
    [
        ("get", "/ocabra/logical-models", None),
        ("get", f"/ocabra/logical-models/{KEY}", None),
        ("get", f"/ocabra/logical-models/{KEY}/compatibility", None),
        ("patch", f"/ocabra/logical-models/{KEY}", {"displayName": "x"}),
        ("post", f"/ocabra/logical-models/{KEY}/deployments", {"backend": "sglang"}),
        ("delete", f"/ocabra/logical-models/{KEY}/deployments/sglang", None),
    ],
)
def test_un_usuario_normal_no_puede_ni_ver_ni_cambiar(store, method, path, json) -> None:
    kwargs = {"json": json} if json is not None else {}
    resp = getattr(_client(role="user"), method)(path, **kwargs)
    assert resp.status_code == 403
    assert store.commits == 0


def test_sin_sesion_pide_autenticacion(store) -> None:
    app = _app()
    app.dependency_overrides[get_current_user] = lambda: UserContext(
        user_id=None, username="anon", role="user", is_anonymous=True
    )
    assert TestClient(app=app).get("/ocabra/logical-models").status_code == 401


def test_sin_model_manager_da_503_con_retry_after(store) -> None:
    resp = _client(ready=False).get(f"/ocabra/logical-models/{KEY}")
    assert resp.status_code == 503
    assert resp.headers["retry-after"] == "5"


# ── PATCH ──────────────────────────────────────────────────────────────────


def test_patch_cambia_el_nombre_visible(store) -> None:
    with patch.object(md, "set_default_backend", AsyncMock()) as set_default:
        resp = _client().patch(f"/ocabra/logical-models/{KEY}", json={"displayName": "Zeta nuevo"})

    assert resp.status_code == 200
    assert resp.json()["displayName"] == "Zeta nuevo"
    assert store.models[KEY].display_name == "Zeta nuevo"
    assert store.commits == 1
    set_default.assert_not_awaited()


def test_patch_cambia_el_backend_por_defecto_con_los_servicios_de_la_app(store) -> None:
    app = _app()

    async def _switch(model_key, backend, *, model_manager, profile_registry):
        assert model_manager is app.state.model_manager
        assert profile_registry is app.state.profile_registry
        store.models[model_key].default_backend = backend

    with patch.object(md, "set_default_backend", AsyncMock(side_effect=_switch)) as set_default:
        resp = TestClient(app=app).patch(
            f"/ocabra/logical-models/{KEY}", json={"defaultBackend": "sglang"}
        )

    assert resp.status_code == 200
    set_default.assert_awaited_once()
    assert set_default.await_args.args == (KEY, "sglang")
    body = resp.json()
    assert body["defaultBackend"] == "sglang"
    assert body["deployments"][0]["backend"] == "sglang"
    assert body["deployments"][0]["isDefault"] is True


@pytest.mark.parametrize(
    ("message", "status"),
    [
        (f"Model '{KEY}' not found.", 404),
        (f"Model '{KEY}' has no deployment on backend 'ollama'. Available: sglang, vllm.", 400),
    ],
)
def test_patch_traduce_los_errores_del_cambio_de_backend(store, message, status) -> None:
    with patch.object(
        md, "set_default_backend", AsyncMock(side_effect=md.DeploymentError(message))
    ):
        resp = _client().patch(f"/ocabra/logical-models/{KEY}", json={"defaultBackend": "ollama"})
    assert resp.status_code == status
    assert resp.json()["detail"] == message


def test_patch_de_modelo_desconocido_da_404_sin_escribir(store) -> None:
    resp = _client().patch("/ocabra/logical-models/nope:1b", json={"displayName": "x"})
    assert resp.status_code == 404
    assert store.commits == 0


def test_patch_rechaza_campos_que_no_se_pueden_editar(store) -> None:
    resp = _client().patch(f"/ocabra/logical-models/{KEY}", json={"modelKey": "otro"})
    assert resp.status_code == 422
    assert store.commits == 0


# ── POST /deployments ──────────────────────────────────────────────────────


def test_anadir_despliegue_pasa_origen_y_config_y_devuelve_avisos(store) -> None:
    app = _app()

    async def _add(model_key, backend, **kw):
        store.configs.append(_config(backend, artifact={"kind": "hf_repo", "ref": "Org/Zeta-7B"}))
        return {"setup_warnings": ["no cabe con 128k; se deja en 32k"]}

    store.configs = [c for c in store.configs if c.backend_type == "vllm"]
    with patch.object(md, "add_deployment", AsyncMock(side_effect=_add)) as add:
        resp = TestClient(app=app).post(
            f"/ocabra/logical-models/{KEY}/deployments",
            json={
                "backend": "sglang",
                "sourceBackend": "vllm",
                "extraConfig": {"sglang": {"tp": 2}},
            },
        )

    assert resp.status_code == 201
    assert add.await_args.args == (KEY, "sglang")
    kw = add.await_args.kwargs
    assert kw["source_backend"] == "vllm"
    assert kw["extra_config"] == {"sglang": {"tp": 2}}
    assert kw["model_manager"] is app.state.model_manager
    assert kw["profile_registry"] is app.state.profile_registry
    assert kw["app_state"] is app.state
    body = resp.json()
    assert body["setupWarnings"] == ["no cabe con 128k; se deja en 32k"]
    assert {d["backend"] for d in body["deployments"]} == {"vllm", "sglang"}


def test_anadir_despliegue_sin_avisos_devuelve_lista_vacia(store) -> None:
    with patch.object(md, "add_deployment", AsyncMock(return_value={"setup_warnings": None})):
        resp = _client().post(
            f"/ocabra/logical-models/{KEY}/deployments", json={"backend": "ollama"}
        )
    assert resp.status_code == 201
    assert resp.json()["setupWarnings"] == []


def test_no_se_anade_un_backend_que_no_esta_instalado(store) -> None:
    with patch.object(md, "add_deployment", AsyncMock()) as add:
        resp = _client(installed={"vllm"}).post(
            f"/ocabra/logical-models/{KEY}/deployments", json={"backend": "sglang"}
        )
    assert resp.status_code == 400
    assert "sglang" in resp.json()["detail"]
    add.assert_not_awaited()


@pytest.mark.parametrize(
    ("message", "status"),
    [
        (f"Model '{KEY}' not found.", 404),
        (f"Model '{KEY}' already has a 'sglang' deployment.", 400),
        ("Backend 'whisper' cannot serve a hf_repo artifact.", 400),
    ],
)
def test_anadir_despliegue_traduce_los_errores(store, message, status) -> None:
    with patch.object(md, "add_deployment", AsyncMock(side_effect=md.DeploymentError(message))):
        resp = _client().post(
            f"/ocabra/logical-models/{KEY}/deployments", json={"backend": "sglang"}
        )
    assert resp.status_code == status
    assert resp.json()["detail"] == message


def test_anadir_despliegue_sin_backend_es_422(store) -> None:
    resp = _client().post(f"/ocabra/logical-models/{KEY}/deployments", json={"source": "vllm"})
    assert resp.status_code == 422


# ── DELETE /deployments/{backend} ──────────────────────────────────────────


def test_quitar_despliegue_devuelve_el_nuevo_por_defecto(store) -> None:
    result = {
        "model_key": KEY,
        "removed": f"vllm/{KEY}",
        "new_default_backend": "sglang",
    }
    with patch.object(md, "remove_deployment", AsyncMock(return_value=result)) as remove:
        resp = _client().delete(f"/ocabra/logical-models/{KEY}/deployments/vllm")

    assert resp.status_code == 200
    assert remove.await_args.args == (KEY, "vllm")
    assert resp.json() == {
        "modelKey": KEY,
        "removed": f"vllm/{KEY}",
        "newDefaultBackend": "sglang",
    }


def test_quitar_despliegue_inexistente_da_404(store) -> None:
    err = md.DeploymentError(f"Model '{KEY}' has no 'ollama' deployment.")
    with patch.object(md, "remove_deployment", AsyncMock(side_effect=err)):
        resp = _client().delete(f"/ocabra/logical-models/{KEY}/deployments/ollama")
    assert resp.status_code == 404
    assert "ollama" in resp.json()["detail"]


# ── Con la BD de pruebas real ──────────────────────────────────────────────


DB_KEY = "zz-test-logical-api:1b"


@pytest.fixture
async def db_model():
    from ocabra.database import AsyncSessionLocal

    async def _cleanup():
        async with AsyncSessionLocal() as session:
            await session.execute(sa.delete(ModelConfig).where(ModelConfig.model_key == DB_KEY))
            await session.execute(sa.delete(LogicalModel).where(LogicalModel.model_key == DB_KEY))
            await session.commit()

    await _cleanup()
    async with AsyncSessionLocal() as session:
        session.add(LogicalModel(model_key=DB_KEY, default_backend="vllm"))
        await session.flush()
        session.add(
            ModelConfig(
                model_id=f"vllm/{DB_KEY}",
                model_key=DB_KEY,
                backend_type="vllm",
                artifact={"kind": "hf_repo", "source": "hf", "ref": "Org/Zz-1B"},
            )
        )
        await session.commit()
    yield DB_KEY
    await _cleanup()


@requires_db
async def test_con_bd_real_lista_detalle_y_renombrado(db_model) -> None:
    from httpx import ASGITransport, AsyncClient

    async with AsyncClient(transport=ASGITransport(app=_app()), base_url="http://t") as client:
        listed = (await client.get("/ocabra/logical-models")).json()
        mine = [m for m in listed if m["modelKey"] == db_model]
        assert len(mine) == 1
        assert [d["modelId"] for d in mine[0]["deployments"]] == [f"vllm/{db_model}"]

        resp = await client.patch(f"/ocabra/logical-models/{db_model}", json={"displayName": "ZZ"})
        assert resp.status_code == 200
        assert resp.json()["displayName"] == "ZZ"

        again = (await client.get(f"/ocabra/logical-models/{db_model}")).json()
        assert again["displayName"] == "ZZ"
        assert again["deployments"][0]["artifact"] == {
            "kind": "hf_repo",
            "source": "hf",
            "ref": "Org/Zz-1B",
        }
