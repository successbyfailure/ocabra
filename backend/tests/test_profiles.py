"""Tests for Model Profiles: CRUD, cascade, uniqueness, assets, is_default constraint."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from ocabra.core.profile_registry import ProfileRegistry, _is_valid_slug

# ── Slug validation ──────────────────────────────────────────


class TestSlugValidation:
    def test_valid_slugs(self):
        assert _is_valid_slug("my-profile")
        assert _is_valid_slug("qwen3-8b-chat")
        assert _is_valid_slug("whisper-large-v3")
        assert _is_valid_slug("a")
        assert _is_valid_slug("model.v2")

    def test_invalid_slugs(self):
        assert not _is_valid_slug("")
        assert not _is_valid_slug("-starts-with-dash")
        assert not _is_valid_slug("Has/Slash")
        assert not _is_valid_slug("HAS_UPPER")
        assert not _is_valid_slug("a" * 513)
        assert not _is_valid_slug(".dotstart")


# ── Helpers for in-memory testing ────────────────────────────


def _make_profile(**overrides):
    """Create a SimpleNamespace that looks enough like a ModelProfile for cache tests."""
    defaults = {
        "profile_id": "test-profile",
        "profile_kind": "execution",
        "base_model_id": "vllm/my-model",
        "display_name": "Test Profile",
        "description": None,
        "category": "llm",
        "load_overrides": None,
        "request_defaults": None,
        "assets": None,
        "routing_targets": None,
        "runtime_policy": None,
        "runtime_presets": [],
        "enabled": True,
        "is_default": False,
        "created_at": None,
        "updated_at": None,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestProfileRegistryCache:
    """Test the in-memory cache behaviour of ProfileRegistry (no DB)."""

    @pytest.fixture
    def registry(self):
        r = ProfileRegistry()
        return r

    @pytest.mark.asyncio
    async def test_get_returns_none_for_missing(self, registry):
        result = await registry.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_list_by_model_filters(self, registry):
        p1 = _make_profile(profile_id="a", base_model_id="vllm/m1")
        p2 = _make_profile(profile_id="b", base_model_id="vllm/m2")
        p3 = _make_profile(profile_id="c", base_model_id="vllm/m1")
        registry._profiles = {"a": p1, "b": p2, "c": p3}

        result = await registry.list_by_model("vllm/m1")
        assert len(result) == 2
        assert {r.profile_id for r in result} == {"a", "c"}

    @pytest.mark.asyncio
    async def test_list_enabled_filters(self, registry):
        p1 = _make_profile(profile_id="a", enabled=True)
        p2 = _make_profile(profile_id="b", enabled=False)
        registry._profiles = {"a": p1, "b": p2}

        result = await registry.list_enabled()
        assert len(result) == 1
        assert result[0].profile_id == "a"

    @pytest.mark.asyncio
    async def test_list_all(self, registry):
        p1 = _make_profile(profile_id="a")
        p2 = _make_profile(profile_id="b")
        registry._profiles = {"a": p1, "b": p2}

        result = await registry.list_all()
        assert len(result) == 2


# ── DB-backed tests using mocked session ─────────────────────


class _FakeScalarResult:
    def __init__(self, items):
        self._items = items

    def all(self):
        return self._items

    def scalars(self):
        return self


class _FakeResult:
    def __init__(self, item=None, items=None):
        self._item = item
        self._items = items or []

    def scalar_one_or_none(self):
        return self._item

    def scalars(self):
        return _FakeScalarResult(self._items)


def _make_session(*, model_exists=True, profiles=None):
    """Create a mock AsyncSession."""
    session = AsyncMock()
    profiles = profiles or []

    # For model existence check
    model_result = _FakeResult(
        item=SimpleNamespace(model_id="vllm/test-model") if model_exists else None
    )
    # For profile lookups
    profile_result = _FakeResult(items=profiles)

    # execute returns different results depending on the query
    call_count = {"n": 0}

    async def _execute(stmt):
        call_count["n"] += 1
        # First call is usually the model existence check for create
        if call_count["n"] == 1:
            return model_result
        return profile_result

    session.execute = _execute

    async def _commit():
        pass

    session.commit = _commit

    async def _refresh(obj):
        pass

    session.refresh = _refresh

    async def _delete(obj):
        pass

    session.delete = _delete

    def _add(obj):
        pass

    session.add = _add

    return session


class TestProfileRegistryCRUD:
    @pytest.mark.asyncio
    async def test_create_router_without_base_model(self):
        registry = ProfileRegistry()
        registry._profiles["target"] = _make_profile(profile_id="target")
        session = _make_session()

        profile = await registry.create(
            session,
            profile_id="recommended",
            profile_kind="router",
            base_model_id=None,
            routing_targets=["target"],
        )

        assert profile.profile_kind == "router"
        assert profile.base_model_id is None
        assert profile.routing_targets == ["target"]

    @pytest.mark.asyncio
    async def test_router_rejects_missing_target(self):
        registry = ProfileRegistry()
        with pytest.raises(ValueError, match="not found"):
            await registry.create(
                _make_session(),
                profile_id="recommended",
                profile_kind="router",
                base_model_id=None,
                routing_targets=["missing"],
            )

    @pytest.mark.asyncio
    async def test_create_validates_slug(self):
        registry = ProfileRegistry()
        session = _make_session()
        with pytest.raises(ValueError, match="Invalid profile_id"):
            await registry.create(
                session,
                profile_id="INVALID/slug",
                base_model_id="vllm/test-model",
            )

    @pytest.mark.asyncio
    async def test_create_rejects_duplicate(self):
        registry = ProfileRegistry()
        registry._profiles["existing"] = _make_profile(profile_id="existing")
        session = _make_session()
        with pytest.raises(ValueError, match="already exists"):
            await registry.create(
                session,
                profile_id="existing",
                base_model_id="vllm/test-model",
            )

    @pytest.mark.asyncio
    async def test_create_rejects_invalid_category(self):
        registry = ProfileRegistry()
        session = _make_session()
        with pytest.raises(ValueError, match="Invalid category"):
            await registry.create(
                session,
                profile_id="valid-slug",
                base_model_id="vllm/test-model",
                category="invalid",
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("category", ["embedding", "rerank", "video_upscaling"])
    async def test_create_accepts_non_generative_categories(self, category):
        registry = ProfileRegistry()
        session = _make_session()
        profile = await registry.create(
            session,
            profile_id=f"valid-{category.replace('_', '-')}",
            base_model_id="vllm/test-model",
            category=category,
        )
        assert profile.category == category

    @pytest.mark.asyncio
    async def test_create_rejects_missing_base_model(self):
        registry = ProfileRegistry()
        session = _make_session(model_exists=False)
        with pytest.raises(ValueError, match="not found"):
            await registry.create(
                session,
                profile_id="valid-slug",
                base_model_id="vllm/nonexistent",
            )

    @pytest.mark.asyncio
    async def test_create_success(self):
        registry = ProfileRegistry()
        session = _make_session(model_exists=True)
        profile = await registry.create(
            session,
            profile_id="my-new-profile",
            base_model_id="vllm/test-model",
            display_name="My New Profile",
            category="llm",
        )
        assert profile.profile_id == "my-new-profile"
        assert profile.base_model_id == "vllm/test-model"
        assert "my-new-profile" in registry._profiles

    @pytest.mark.asyncio
    async def test_delete_removes_from_cache(self):
        registry = ProfileRegistry()
        fake_profile = _make_profile(profile_id="to-delete")
        registry._profiles["to-delete"] = fake_profile

        session = AsyncMock()

        async def _execute(stmt):
            return _FakeResult(item=fake_profile)

        session.execute = _execute

        async def _commit():
            pass

        session.commit = _commit

        async def _delete(obj):
            pass

        session.delete = _delete

        await registry.delete(session, "to-delete")
        assert "to-delete" not in registry._profiles

    @pytest.mark.asyncio
    async def test_delete_nonexistent_raises(self):
        registry = ProfileRegistry()
        session = AsyncMock()

        async def _execute(stmt):
            return _FakeResult(item=None)

        session.execute = _execute
        with pytest.raises(ValueError, match="not found"):
            await registry.delete(session, "nonexistent")


# ── Alias create/delete must keep the cached profile.aliases in sync ────
#
# Regression: a GET right after create/delete used to serve a stale aliases
# list until the next restart repopulated the registry from the DB. Root
# cause: self._aliases (flat dict) was updated, but self._profiles[id] is a
# long-lived cached ORM instance whose .aliases relationship was loaded once
# at startup and never refreshed by writes through a separate session.


class TestProfileAliasCacheSync:
    @pytest.mark.asyncio
    async def test_create_alias_appends_to_cached_profile_aliases(self):
        registry = ProfileRegistry()
        profile = _make_profile(profile_id="target", aliases=[])
        registry._profiles["target"] = profile
        session = AsyncMock()

        alias = await registry.create_alias(
            session, alias_id="target-alias", profile_id="target"
        )

        assert alias in profile.aliases
        assert registry._aliases["target-alias"] is alias

    @pytest.mark.asyncio
    async def test_delete_alias_removes_from_cached_profile_aliases(self):
        registry = ProfileRegistry()
        existing_alias = SimpleNamespace(alias_id="target-alias", profile_id="target")
        profile = _make_profile(profile_id="target", aliases=[existing_alias])
        registry._profiles["target"] = profile
        registry._aliases["target-alias"] = existing_alias
        session = AsyncMock()

        await registry.delete_alias(session, "target-alias")

        assert profile.aliases == []
        assert "target-alias" not in registry._aliases


# ── Auto default-profile creation on model registration ─────


class TestOnModelAddedHook:
    """Regression against the ``llama-eus-8b`` incident (2026-08-18): a
    llama.cpp model was registered via the downloads path but no default
    profile was created — the OpenAI-shaped endpoints look up by
    ``profile_id``, not by canonical ``model_id``, so the model stayed
    invisible in ``/v1/models`` and ``model_not_found`` in the playground.

    Before the fix ``ensure_default_profiles`` only ran on startup and after
    the Ollama inventory loop; runtime add_model paths (POST /models,
    downloads, trtllm compile) had no post-hook.
    """

    @staticmethod
    def _model(model_id: str, backend_type: str = "llama_cpp", display_name: str | None = None):
        return SimpleNamespace(
            model_id=model_id,
            backend_type=backend_type,
            display_name=display_name,
        )

    @pytest.mark.asyncio
    async def test_creates_default_profile_when_missing(self):
        registry = ProfileRegistry()
        session = _make_session(model_exists=True)
        created = await registry._ensure_default_profile_for(
            session,
            self._model(
                "llama_cpp/mradermacher/Llama-eus-8B-GGUF::Llama-eus-8B.Q4_K_M",
                display_name="Llama-eus-8B (Q4_K_M)",
            ),
        )
        assert created is not None, "expected a profile to be created"
        assert created in registry._profiles
        # Slug should collapse repo/artifact into a friendly form.
        assert "/" not in created and "::" not in created
        prof = registry._profiles[created]
        assert prof.is_default is True
        assert prof.base_model_id == (
            "llama_cpp/mradermacher/Llama-eus-8B-GGUF::Llama-eus-8B.Q4_K_M"
        )

    @pytest.mark.asyncio
    async def test_noop_when_profile_already_exists(self):
        """A model that already has a profile must not get a duplicate default.

        Otherwise every restart (which re-runs the sweep) would spam duplicate
        slugs or clobber the operator's manually-picked ``is_default``.
        """
        registry = ProfileRegistry()
        existing = _make_profile(profile_id="already-there")
        existing.base_model_id = "vllm/existing-model"
        registry._profiles["already-there"] = existing
        session = _make_session()
        created = await registry._ensure_default_profile_for(
            session,
            self._model("vllm/existing-model", backend_type="vllm"),
        )
        assert created is None
        assert list(registry._profiles.keys()) == ["already-there"]

    @pytest.mark.asyncio
    async def test_slug_collision_gets_deterministic_suffix(self):
        registry = ProfileRegistry()
        registry._profiles["flux"] = _make_profile(
            profile_id="flux",
            base_model_id="diffusers/old-flux",
        )
        session = _make_session(model_exists=True)
        model = self._model(
            "diffusers/new-flux",
            backend_type="diffusers",
            display_name="Flux",
        )

        created = await registry._ensure_default_profile_for(session, model)

        assert created is not None
        assert created.startswith("flux-")
        assert registry._profiles[created].base_model_id == model.model_id

    @pytest.mark.asyncio
    async def test_skips_diarized_variants_but_not_gguf(self):
        """Guardrail matching the existing ``ensure_default_profiles`` behaviour:
        the ``::`` suffix on whisper diarized variants is a legacy internal marker
        and must not get a profile of its own; on llama.cpp/bitnet GGUF models
        the ``::`` is the artifact separator (repo::file) and IS legitimate.
        """
        registry = ProfileRegistry()
        session = _make_session(model_exists=True)

        # Whisper diarized-suffix: skipped.
        skipped = await registry._ensure_default_profile_for(
            session,
            self._model(
                "whisper/openai/whisper-large-v3::81443edb3742",
                backend_type="whisper",
            ),
        )
        assert skipped is None

        # llama.cpp with :: artifact: NOT skipped.
        created = await registry._ensure_default_profile_for(
            session,
            self._model(
                "llama_cpp/some-org/some-repo::model.Q4_K_M.gguf",
                backend_type="llama_cpp",
                display_name="Some GGUF",
            ),
        )
        assert created is not None
        assert created in registry._profiles

    @pytest.mark.asyncio
    async def test_on_model_added_opens_own_session(self, monkeypatch):
        """The public hook manages its own DB session so call sites in the
        API layer don't need to thread one through. Failures inside the hook
        must not propagate — the model registration is atomic on its own.
        """
        from contextlib import asynccontextmanager

        registry = ProfileRegistry()

        target = self._model("vllm/hooked-model", backend_type="vllm", display_name="Hooked")
        session = _make_session(model_exists=True)

        # Second call in _make_session flow: mimic the direct lookup by model_id
        # inside on_model_added, then fall through to the create path.
        call_seq = {"n": 0}

        async def _execute(stmt):
            call_seq["n"] += 1
            if call_seq["n"] == 1:
                # Fetch of the ModelConfig row.
                return _FakeResult(item=target)
            # Subsequent internal check by `create` for base-model existence.
            return _FakeResult(item=target)

        session.execute = _execute

        @asynccontextmanager
        async def _fake_asl():
            yield session

        monkeypatch.setattr(
            "ocabra.database.AsyncSessionLocal",
            _fake_asl,
        )

        slug = await registry.on_model_added("vllm/hooked-model")
        assert slug is not None
        assert slug in registry._profiles

    @pytest.mark.asyncio
    async def test_on_model_added_swallows_errors(self, monkeypatch):
        """If the DB is unhappy the hook must not blow up the caller."""
        from contextlib import asynccontextmanager

        registry = ProfileRegistry()

        @asynccontextmanager
        async def _boom():
            raise RuntimeError("db is down")
            yield  # pragma: no cover

        monkeypatch.setattr("ocabra.database.AsyncSessionLocal", _boom)
        # Should not raise.
        result = await registry.on_model_added("vllm/anything")
        assert result is None


# ── Asset path traversal tests ───────────────────────────────


class TestAssetPathTraversal:
    def test_path_within_base(self):
        from ocabra.api.internal.profiles import _is_path_within_base

        base = Path("/data/profiles")
        assert _is_path_within_base(Path("/data/profiles/my-profile/audio.wav"), base)
        assert not _is_path_within_base(Path("/data/profiles/../etc/passwd"), base)
        assert not _is_path_within_base(Path("/etc/passwd"), base)

    def test_allowed_extensions(self):
        from ocabra.api.internal.profiles import ALLOWED_ASSET_EXTENSIONS

        assert ".wav" in ALLOWED_ASSET_EXTENSIONS
        assert ".mp3" in ALLOWED_ASSET_EXTENSIONS
        assert ".safetensors" in ALLOWED_ASSET_EXTENSIONS
        assert ".exe" not in ALLOWED_ASSET_EXTENSIONS
        assert ".sh" not in ALLOWED_ASSET_EXTENSIONS


# ── is_default constraint tests ──────────────────────────────


class TestIsDefaultConstraint:
    @pytest.mark.asyncio
    async def test_create_with_is_default_clears_previous(self):
        """When creating a profile with is_default=True, existing defaults are cleared."""
        registry = ProfileRegistry()

        # Pre-populate with an existing default
        existing_default = _make_profile(
            profile_id="old-default",
            base_model_id="vllm/test-model",
            is_default=True,
        )
        registry._profiles["old-default"] = existing_default

        # Mock session — create() first checks model exists, then calls _clear_default
        session = AsyncMock()
        call_count = {"n": 0}

        async def _execute(stmt):
            call_count["n"] += 1
            if call_count["n"] == 1:
                # First call: model existence check (select ModelConfig)
                return _FakeResult(item=SimpleNamespace(model_id="vllm/test-model"))
            if call_count["n"] == 2:
                # Second call: _clear_default query (select existing defaults)
                return _FakeResult(items=[existing_default])
            # Subsequent: empty
            return _FakeResult(items=[])

        session.execute = _execute

        async def _commit():
            pass

        session.commit = _commit

        async def _refresh(obj):
            pass

        session.refresh = _refresh
        session.add = MagicMock()

        profile = await registry.create(
            session,
            profile_id="new-default",
            base_model_id="vllm/test-model",
            is_default=True,
        )
        assert profile.is_default is True
        assert "new-default" in registry._profiles


# ── Migration slug helper test ───────────────────────────────


class TestMigrationSlugify:
    def test_slugify(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "migration_0010",
            str(Path(__file__).resolve().parent.parent / "alembic" / "versions" / "0010_model_profiles.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert mod._slugify("Qwen/Qwen3-8B") == "qwen-qwen3-8b"
        assert (
            mod._slugify("meta-llama/Llama-3.3-70B-Instruct") == "meta-llama-llama-3.3-70b-instruct"
        )
        assert mod._slugify("whisper-large-v3") == "whisper-large-v3"
        assert mod._slugify("My Model Name") == "my-model-name"
        assert mod._slugify("a/b/c") == "a-b-c"

    def test_backend_category_mapping(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "migration_0010",
            str(Path(__file__).resolve().parent.parent / "alembic" / "versions" / "0010_model_profiles.py"),
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        assert mod._BACKEND_CATEGORY["vllm"] == "llm"
        assert mod._BACKEND_CATEGORY["whisper"] == "stt"
        assert mod._BACKEND_CATEGORY["tts"] == "tts"
        assert mod._BACKEND_CATEGORY["diffusers"] == "image"
        assert mod._BACKEND_CATEGORY["acestep"] == "music"


# ── ProfileOut schema test ───────────────────────────────────


class TestProfileSchema:
    def test_profile_out_from_attributes(self):
        from ocabra.schemas.profiles import ProfileOut

        profile = _make_profile(
            profile_id="test",
            base_model_id="vllm/model",
            category="llm",
            enabled=True,
            is_default=False,
        )
        out = ProfileOut.model_validate(profile)
        assert out.profile_id == "test"
        assert out.base_model_id == "vllm/model"

    def test_profile_create_rejects_extra(self):
        from pydantic import ValidationError

        from ocabra.schemas.profiles import ProfileCreate

        with pytest.raises(ValidationError):
            ProfileCreate(profile_id="x", extra_field="bad")


# ── Runtime preset schema/registry tests ─────────────────────


class TestRuntimePresetSchema:
    def test_fixed_context_requires_tokens(self):
        from pydantic import ValidationError

        from ocabra.schemas.profiles import RuntimePresetCreate

        with pytest.raises(ValidationError, match="context_tokens is required"):
            RuntimePresetCreate(
                preset_key="normal",
                label="Normal",
                context_mode="fixed",
            )

    def test_max_context_rejects_fixed_value(self):
        from pydantic import ValidationError

        from ocabra.schemas.profiles import RuntimePresetCreate

        with pytest.raises(ValidationError, match="must be null"):
            RuntimePresetCreate(
                preset_key="max",
                label="Maximum",
                context_mode="max",
                context_tokens=262144,
            )

    def test_default_must_be_enabled(self):
        from pydantic import ValidationError

        from ocabra.schemas.profiles import RuntimePresetCreate

        with pytest.raises(ValidationError, match="must be enabled"):
            RuntimePresetCreate(
                preset_key="normal",
                label="Normal",
                context_tokens=65536,
                enabled=False,
                is_default=True,
            )

    def test_forced_placement_requires_gpus(self):
        from pydantic import ValidationError

        from ocabra.schemas.profiles import RuntimePresetCreate

        with pytest.raises(ValidationError, match="preferred_gpus is required"):
            RuntimePresetCreate(
                preset_key="normal",
                label="Normal",
                context_tokens=65536,
                placement_policy="forced",
            )

    def test_max_preset_is_valid_without_context_tokens(self):
        from ocabra.schemas.profiles import RuntimePresetCreate

        preset = RuntimePresetCreate(
            preset_key="max",
            label="Maximum",
            context_mode="max",
            parallelism=2,
            kv_cache_dtype="q8",
        )
        assert preset.context_tokens is None
        assert preset.parallelism == 2


class TestRuntimePresetRegistry:
    @pytest.mark.asyncio
    async def test_first_preset_becomes_enabled_default(self):
        registry = ProfileRegistry()
        profile = _make_profile(profile_id="gemma4-12b")
        registry._profiles[profile.profile_id] = profile
        session = AsyncMock()
        session.add = MagicMock()
        registry._reload_profile = AsyncMock(return_value=profile)

        preset = await registry.create_runtime_preset(
            session,
            profile.profile_id,
            {
                "preset_key": "normal",
                "label": "Normal",
                "context_tokens": 65536,
                "enabled": False,
                "is_default": False,
            },
        )

        assert preset.enabled is True
        assert preset.is_default is True
        session.add.assert_called_once_with(preset)

    @pytest.mark.asyncio
    async def test_duplicate_preset_key_is_rejected(self):
        registry = ProfileRegistry()
        existing = SimpleNamespace(
            preset_key="normal",
            priority=100,
            context_tokens=65536,
        )
        profile = _make_profile(profile_id="gemma4-12b", runtime_presets=[existing])
        registry._profiles[profile.profile_id] = profile

        with pytest.raises(ValueError, match="already exists"):
            await registry.create_runtime_preset(
                AsyncMock(),
                profile.profile_id,
                {
                    "preset_key": "normal",
                    "label": "Normal",
                    "context_tokens": 65536,
                },
            )

    @pytest.mark.asyncio
    async def test_cannot_clear_current_default_directly(self):
        from ocabra.db.model_config import ProfileRuntimePreset

        registry = ProfileRegistry()
        profile = _make_profile(profile_id="gemma4-12b")
        registry._profiles[profile.profile_id] = profile
        preset = ProfileRuntimePreset(
            profile_id=profile.profile_id,
            preset_key="normal",
            label="Normal",
            context_mode="fixed",
            context_tokens=65536,
            parallelism=2,
            kv_cache_dtype="q8",
            placement_policy="auto",
            enabled=True,
            is_default=True,
            priority=100,
        )
        registry._get_runtime_preset_row = AsyncMock(return_value=preset)

        with pytest.raises(ValueError, match="Set another runtime preset"):
            await registry.update_runtime_preset(
                AsyncMock(),
                profile.profile_id,
                "normal",
                {"is_default": False},
            )
