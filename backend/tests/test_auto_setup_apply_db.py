"""apply_setup contra Postgres: el peldaño por defecto sembrado al dar de alta
un modelo no estaba en el perfil en caché y rompía uq_profile_runtime_preset_default
(Qwen4-35B-A3B, 05/12)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

from sqlalchemy import select

from ocabra.core import auto_setup as au
from ocabra.core.profile_registry import ProfileRegistry
from tests.conftest import requires_db


async def _profile_with_seeded_default():
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.model_config import LogicalModel, ModelConfig

    key = f"test/apply-{uuid.uuid4().hex[:8]}"
    model_id = f"llamacpp_mks/{key}"
    async with AsyncSessionLocal() as session:
        session.add(LogicalModel(model_key=key, default_backend="llamacpp_mks"))
        session.add(ModelConfig(model_id=model_id, model_key=key, backend_type="llamacpp_mks"))
        await session.commit()
    registry = ProfileRegistry()
    profile_id = f"apply-{uuid.uuid4().hex[:8]}"
    async with AsyncSessionLocal() as session:
        await registry.create(session, profile_id=profile_id, base_model_id=model_id, is_default=True)
    # Lo que ve auto_configure: el perfil leído antes de la siembra.
    stale = SimpleNamespace(profile_id=profile_id, runtime_presets=[])
    async with AsyncSessionLocal() as session:
        await registry.create_runtime_preset(
            session, profile_id,
            {"preset_key": "normal", "label": "normal", "context_mode": "max", "parallelism": 1,
             "kv_cache_dtype": "q8", "placement_policy": "auto", "is_default": True},
        )
    return registry, stale, model_id, key


async def _cleanup(model_id, key):
    from sqlalchemy import delete

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.model_config import LogicalModel, ModelConfig, ModelProfile

    async with AsyncSessionLocal() as session:
        await session.execute(delete(ModelProfile).where(ModelProfile.base_model_id == model_id))
        await session.execute(delete(ModelConfig).where(ModelConfig.model_id == model_id))
        await session.execute(delete(LogicalModel).where(LogicalModel.model_key == key))
        await session.commit()


@requires_db
async def test_sustituye_el_peldano_sembrado_aunque_el_perfil_en_cache_no_lo_tenga():
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.model_config import ProfileRuntimePreset

    registry, stale, model_id, key = await _profile_with_seeded_default()
    try:
        plan = au.SetupPlan()
        plan.rungs = [
            au.Rung(key="normal", label="3090 · 64k", gpus=[1], context=65536, placement={}),
            au.Rung(key="extended", label="Dual · 256k", gpus=[1, 0], context=262144,
                    placement={"split_mode": "layer", "tensor_split": [22000.0, 10000.0]}),
        ]
        keys = await au.apply_setup(registry, stale, plan)
        assert keys == ["normal", "extended"]
        async with AsyncSessionLocal() as session:
            rows = (await session.execute(
                select(ProfileRuntimePreset).where(ProfileRuntimePreset.profile_id == stale.profile_id)
            )).scalars().all()
        by_key = {r.preset_key: r for r in rows}
        assert set(by_key) == {"normal", "extended"}
        assert by_key["normal"].is_default and by_key["normal"].context_tokens == 65536
        assert not by_key["extended"].is_default
        # La caché del registro también queda al día.
        assert {p.preset_key for p in await registry.list_runtime_presets(stale.profile_id)} == {"normal", "extended"}
    finally:
        await _cleanup(model_id, key)
