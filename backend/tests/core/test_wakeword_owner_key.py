"""La preparación de una palabra de activación llama a la API con una clave
temporal **del usuario que la encargó** (sus permisos, sus estadísticas), no
con un usuario de servicio administrador (decidido con el usuario el 06/12)."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from ocabra.core import wakeword_manager as wm
from tests.conftest import requires_db


def _manager():
    return wm.WakewordManager.__new__(wm.WakewordManager)


async def test_motores_sin_permiso_se_rechazan_al_encargar(monkeypatch):
    manager = _manager()

    async def profiles():
        return [
            (SimpleNamespace(profile_id="qwen3-tts-1.7b-base", base_model_id="tts/Qwen/X"), "tts", None),
            (SimpleNamespace(profile_id="chatterbox-multilingual", base_model_id="chatterbox/Y"), "chatterbox", None),
        ]

    monkeypatch.setattr(manager, "_profiles", profiles)
    owner = SimpleNamespace(can_access_model=lambda *ids: "tts/Qwen/X" in ids)
    config = {"sources": {"clones": {"enabled": True,
                                     "engines": ["qwen3-tts-1.7b-base", "chatterbox-multilingual"]}}}  # fmt: skip
    with pytest.raises(wm.WakewordError, match="chatterbox-multilingual") as err:
        await manager._check_engine_access(config, owner)
    assert err.value.status == 403
    # Sin clones no hay nada que comprobar.
    await manager._check_engine_access({"sources": {"clones": {"enabled": False}}}, owner)


@requires_db
async def test_clave_temporal_del_dueno_con_su_grupo_y_revocada_al_acabar():
    import sqlalchemy as sa

    from ocabra.core.auth_manager import hash_api_key
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, Group, User

    async with AsyncSessionLocal() as session:
        user = User(username=f"ww-{uuid.uuid4().hex[:8]}", hashed_password="x", role="model_manager")
        group = Group(name=f"ww-{uuid.uuid4().hex[:8]}")
        session.add_all([user, group])
        await session.commit()
        user_id, group_id = user.id, group.id
    job = SimpleNamespace(
        created_by=user_id,
        wake_word="Oye Cabra",
        config={"_owner": {"key_group_id": str(group_id)}},
    )
    manager = _manager()
    try:
        raw, key_id = await manager._mint_job_key(job)
        async with AsyncSessionLocal() as session:
            key = await session.get(ApiKey, key_id)
            assert key.user_id == user_id and key.group_id == group_id
            assert key.key_hash == hash_api_key(raw)
            assert key.expires_at is not None and "temporal" in key.name
        await manager._revoke_key(key_id)
        async with AsyncSessionLocal() as session:
            assert await session.get(ApiKey, key_id) is None
        # Las que quedasen de un reinicio a media preparación se borran al arrancar.
        _, stale_id = await manager._mint_job_key(job)
        await manager._revoke_job_keys()
        async with AsyncSessionLocal() as session:
            assert await session.get(ApiKey, stale_id) is None
    finally:
        async with AsyncSessionLocal() as session:
            await session.execute(sa.delete(ApiKey).where(ApiKey.user_id == user_id))
            await session.execute(sa.delete(User).where(User.id == user_id))
            await session.execute(sa.delete(Group).where(Group.id == group_id))
            await session.commit()


async def test_sin_dueno_no_se_puede_preparar():
    with pytest.raises(wm.WakewordError, match="dueño"):
        await _manager()._mint_job_key(SimpleNamespace(created_by=None, wake_word="x", config={}))
