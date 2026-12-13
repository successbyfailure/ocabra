"""Hierarchy of API keys: a key that creates keys becomes their parent.

A key created from a panel session is a **root** key (``parent_key_id`` NULL).
A key created with another key hangs from it, so an integrator (Fulcrum, Coder)
holding one key can make a key per container and later list and revoke them
without seeing or touching the user's other keys:

* With an API key, ``GET /ocabra/auth/keys`` lists only the caller's
  descendants and ``DELETE /ocabra/auth/keys/{id}`` only accepts the caller
  itself or a descendant. A panel session keeps seeing every key of the user.
* Revoking a key revokes its whole subtree (:func:`revoke_key_tree`): every
  revocation path (own, admin) goes through here.
* A child never outlives its parent: its expiry is capped at the parent's.
* Managing keys with a **descendant** key needs the explicit
  :data:`~ocabra.core.api_key_scopes.KEYS_MANAGE` scope, which a child never
  inherits (:func:`inherited_scopes`). Root keys keep their previous rights
  (unscoped root keys may manage keys, as Coder does today).

The tree is walked with a recursive CTE, so the depth is not limited; in
practice it is one or two levels (user → integrator key → container keys).
A future OIDC token exchange (audience ``ocabra``) would mint a root key with
``keys:manage``: nothing here assumes how the root was created.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable

from fastapi import HTTPException
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ocabra.core.api_key_scopes import KEYS_MANAGE


def _as_uuid(value: uuid.UUID | str) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


async def descendant_ids(session: AsyncSession, root_id: uuid.UUID | str) -> list[uuid.UUID]:
    """Ids of every key below ``root_id`` (not including it), any depth."""
    from ocabra.db.auth import ApiKey

    root = _as_uuid(root_id)
    tree = select(ApiKey.id).where(ApiKey.parent_key_id == root).cte("key_tree", recursive=True)
    tree = tree.union_all(select(ApiKey.id).where(ApiKey.parent_key_id == tree.c.id))
    result = await session.execute(select(tree.c.id))
    return list(result.scalars().all())


async def revoke_key_tree(session: AsyncSession, key_id: uuid.UUID | str) -> int:
    """Mark ``key_id`` and all its descendants revoked. Does not commit.

    Returns:
        How many keys were revoked now (already revoked ones do not count).
    """
    from ocabra.db.auth import ApiKey

    ids = [_as_uuid(key_id), *await descendant_ids(session, key_id)]
    result = await session.execute(
        update(ApiKey)
        .where(ApiKey.id.in_(ids), ApiKey.is_revoked.is_(False))
        .values(is_revoked=True)
        .execution_options(synchronize_session="fetch")
    )
    return result.rowcount or 0


def inherited_scopes(parent: Iterable[str]) -> list[str]:
    """Scopes a child gets when created without explicit ones: the parent's,
    minus ``keys:manage`` (a child must be granted it on purpose)."""
    return [s for s in parent if s != KEYS_MANAGE]


def require_key_management(user) -> None:
    """403 when an API key may not manage keys.

    Sessions always may. Root keys are already limited by their scopes
    (``enforce_key_scopes``). A descendant key needs ``keys:manage`` written
    in its scopes: neither being unscoped nor holding ``admin`` is enough, so
    a container key cannot mint or revoke keys unless it was meant to.
    """
    if not user.via_api_key or user.api_key_parent_id is None:
        return
    if KEYS_MANAGE in (user.key_scopes or ()):
        return
    raise HTTPException(
        status_code=403,
        detail={
            "error": {
                "message": (
                    "This API key was created by another key and cannot manage keys "
                    f"without the '{KEYS_MANAGE}' scope."
                ),
                "type": "permission_error",
                "param": None,
                "code": "insufficient_scope",
            }
        },
    )
