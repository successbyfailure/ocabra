"""User management endpoints (system_admin only, except self-service password)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Annotated, Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ocabra.api._deps_auth import UserContext, require_role

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["users"])


# ── Request / response schemas ────────────────────────────────────────────────


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: str
    email: str | None = None


class PatchUserRequest(BaseModel):
    role: str | None = None
    is_active: bool | None = None
    email: str | None = None


class ResetPasswordRequest(BaseModel):
    new_password: str


class ReassignApiKeysRequest(BaseModel):
    key_ids: list[str]
    target_user_id: str


# ── Helpers ───────────────────────────────────────────────────────────────────


def _user_dict(user) -> dict:
    return {
        "id": str(user.id),
        "username": user.username,
        "email": user.email,
        "role": user.role,
        "is_active": user.is_active,
        "created_at": user.created_at.isoformat(),
        # Linked to the OIDC provider (signed in with it at least once).
        "oidc_linked": bool(getattr(user, "oidc_subject", None)),
        "oidc_linked_at": (
            user.oidc_linked_at.isoformat() if getattr(user, "oidc_linked_at", None) else None
        ),
    }


# ── Endpoints ─────────────────────────────────────────────────────────────────


@router.get("/users")
async def list_users(
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> list[dict]:
    """List all users.

    Requires: system_admin

    Returns:
        List of ``{ id, username, email, role, is_active, created_at }``
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).order_by(User.created_at))
        users = result.scalars().all()

    return [_user_dict(u) for u in users]


@router.post("/users", status_code=201)
async def create_user(
    body: CreateUserRequest,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Create a new user.

    Requires: system_admin

    Args:
        body: ``{ username, password, role, email }``

    Returns:
        ``{ id, username, email, role, is_active, created_at }``

    Raises:
        HTTP 400: If the password fails the policy (8+ characters, not a known
            default, not the username).
        HTTP 409: If username already exists.
    """
    from sqlalchemy import or_, select
    from sqlalchemy.exc import IntegrityError

    from ocabra.core.auth_manager import hash_password_async, password_problem
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import Group, User, UserGroup

    problem = password_problem(body.password, body.username)
    if problem:
        raise HTTPException(status_code=400, detail={"error": "weak_password", "message": problem})

    async with AsyncSessionLocal() as session:
        # Pre-check both unique columns so the common case returns 409 with a
        # field-specific message. The IntegrityError catch below still covers
        # races (two concurrent inserts both pass the pre-check) and any other
        # unique constraint we haven't enumerated here.
        clauses = [User.username == body.username]
        if body.email is not None:
            clauses.append(User.email == body.email)
        existing = await session.execute(select(User).where(or_(*clauses)))
        existing_row = existing.scalar_one_or_none()
        if existing_row is not None:
            if existing_row.username == body.username:
                raise HTTPException(
                    status_code=409,
                    detail={"error": "username_taken", "message": "Username already exists"},
                )
            raise HTTPException(
                status_code=409,
                detail={"error": "email_taken", "message": "Email already in use"},
            )

        new_user = User(
            username=body.username,
            hashed_password=await hash_password_async(body.password),
            role=body.role,
            email=body.email,
            is_active=True,
        )
        session.add(new_user)
        try:
            await session.flush()

            # Apply the operator-configured initial memberships. Model access
            # remains user-level and is inherited by every API key.
            from ocabra.config import settings

            initial_names = list(dict.fromkeys(settings.new_user_group_names))
            if initial_names:
                initial_groups = (
                    (await session.execute(select(Group).where(Group.name.in_(initial_names))))
                    .scalars()
                    .all()
                )
                for group in initial_groups:
                    session.add(UserGroup(user_id=new_user.id, group_id=group.id))

            await session.commit()
        except IntegrityError as exc:
            # Race: another request inserted the same username/email between
            # our pre-check and flush, or a constraint we don't pre-check
            # (e.g. some future partial index) was violated.
            await session.rollback()
            msg = str(getattr(exc.orig, "args", [""])[0] or exc).lower()
            if "email" in msg:
                code, message = "email_taken", "Email already in use"
            elif "username" in msg:
                code, message = "username_taken", "Username already exists"
            else:
                code, message = "user_exists", "User already exists"
            logger.info(
                "user_create_conflict",
                username=body.username,
                email=body.email,
                code=code,
                by=caller.username,
            )
            raise HTTPException(
                status_code=409,
                detail={"error": code, "message": message},
            ) from exc
        await session.refresh(new_user)

    logger.info("user_created", username=new_user.username, role=new_user.role, by=caller.username)
    return _user_dict(new_user)


@router.get("/users/{user_id}")
async def get_user(
    user_id: str,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Get a user by ID.

    Requires: system_admin

    Args:
        user_id: UUID of the user to retrieve.

    Returns:
        ``{ id, username, email, role, is_active, created_at }``

    Raises:
        HTTP 404: If the user does not exist.
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.id == parsed_id))
        user = result.scalar_one_or_none()

    if user is None:
        raise HTTPException(status_code=404, detail="User not found")

    return _user_dict(user)


@router.patch("/users/{user_id}")
async def patch_user(
    user_id: str,
    body: PatchUserRequest,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Update a user's role, active status, or email.

    Requires: system_admin

    Args:
        user_id: UUID of the user to update.
        body: ``{ role?, is_active?, email? }``

    Returns:
        Updated ``{ id, username, email, role, is_active, created_at }``

    Raises:
        HTTP 400: If attempting to deactivate or demote own account.
        HTTP 404: If the user does not exist.
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    is_self = caller.user_id is not None and str(parsed_id) == caller.user_id

    if is_self:
        if body.is_active is False:
            raise HTTPException(status_code=400, detail="Cannot deactivate your own account")
        if body.role is not None and body.role != caller.role:
            raise HTTPException(status_code=400, detail="Cannot change your own role")

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.id == parsed_id))
        user = result.scalar_one_or_none()
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")

        if body.role is not None:
            user.role = body.role
        if body.is_active is not None:
            user.is_active = body.is_active
        if body.email is not None:
            user.email = body.email

        user.updated_at = datetime.now(UTC)
        await session.commit()
        await session.refresh(user)

    logger.info("user_patched", target_user_id=user_id, by=caller.username)
    return _user_dict(user)


@router.delete("/users/{user_id}", status_code=204)
async def delete_user(
    user_id: str,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> None:
    """Delete a user.

    Requires: system_admin

    Args:
        user_id: UUID of the user to delete.

    Raises:
        HTTP 400: If attempting to delete own account.
        HTTP 404: If the user does not exist.
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    if caller.user_id is not None and str(parsed_id) == caller.user_id:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.id == parsed_id))
        user = result.scalar_one_or_none()
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")

        await session.delete(user)
        await session.commit()

    logger.info("user_deleted", target_user_id=user_id, by=caller.username)


@router.post("/users/{user_id}/reset-password")
async def reset_user_password(
    user_id: str,
    body: ResetPasswordRequest,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Reset a user's password.

    Requires: system_admin

    Args:
        user_id: UUID of the user whose password will be reset.
        body: ``{ new_password }``

    Returns:
        ``{ message: "password reset" }``

    Raises:
        HTTP 400: If the new password fails the password policy.
        HTTP 404: If the user does not exist.
    """
    from sqlalchemy import select

    from ocabra.core.auth_manager import hash_password_async, password_problem
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.id == parsed_id))
        user = result.scalar_one_or_none()
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")

        problem = password_problem(body.new_password, user.username)
        if problem:
            raise HTTPException(
                status_code=400, detail={"error": "weak_password", "message": problem}
            )
        now = datetime.now(UTC)
        user.hashed_password = await hash_password_async(body.new_password)
        user.updated_at = now
        user.sessions_valid_after = now  # signs the user out everywhere (SEG-19)
        await session.commit()

    logger.info("user_password_reset", target_user_id=user_id, by=caller.username)
    return {"message": "password reset"}


@router.delete("/users/{user_id}/oidc")
async def unlink_user_oidc(
    user_id: str,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Unlink a user from their OIDC identity.

    Requires: system_admin. For a wrong automatic link (by email or
    username): the next OIDC login of that identity links or creates an
    account again from scratch. The user keeps their password, keys and
    groups; an account created by OIDC has no password, so set one first if
    they must keep signing in.

    Args:
        user_id: UUID of the user.

    Returns:
        The user (``oidc_linked: false``).

    Raises:
        HTTP 404: If the user does not exist.
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    async with AsyncSessionLocal() as session:
        user = (
            await session.execute(select(User).where(User.id == parsed_id))
        ).scalar_one_or_none()
        if user is None:
            raise HTTPException(status_code=404, detail="User not found")
        user.oidc_issuer = None
        user.oidc_subject = None
        user.oidc_linked_at = None
        await session.commit()
        await session.refresh(user)
        result = _user_dict(user)

    logger.info("user_oidc_unlinked", target_user_id=user_id, by=caller.username)
    return result


@router.get("/users/{user_id}/keys")
async def list_user_api_keys(
    user_id: str,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> list[dict]:
    """List all API keys for a user (without the raw key value).

    Requires: system_admin

    Args:
        user_id: UUID of the target user.

    Returns:
        List of ``{ id, name, key_prefix, expires_at, last_used_at, is_revoked,
        created_at, request_class, max_role }``

    Raises:
        HTTP 404: If the user does not exist.
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    async with AsyncSessionLocal() as session:
        user_check = await session.execute(select(User).where(User.id == parsed_id))
        if user_check.scalar_one_or_none() is None:
            raise HTTPException(status_code=404, detail="User not found")

        result = await session.execute(
            select(ApiKey).where(ApiKey.user_id == parsed_id).order_by(ApiKey.created_at.desc())
        )
        keys = result.scalars().all()

    return [
        {
            "id": str(k.id),
            "name": k.name,
            "key_prefix": k.key_prefix,
            "expires_at": k.expires_at.isoformat() if k.expires_at else None,
            "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
            "is_revoked": k.is_revoked,
            "created_at": k.created_at.isoformat(),
            "request_class": k.request_class,
            "max_role": k.max_role,
            "scopes": k.scopes,
            "parent_key_id": str(k.parent_key_id) if k.parent_key_id else None,
        }
        for k in keys
    ]


@router.get("/api-keys")
async def list_all_api_keys(
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> list[dict]:
    """List every API key across all users, with owner info.

    Requires: system_admin. Powers the admin "all keys" view with bulk
    reassignment. Never returns the raw key value.

    Returns:
        List of ``{ id, name, key_prefix, expires_at, last_used_at, is_revoked,
        created_at, user_id, username, request_class, max_role }``
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(ApiKey, User.username)
            .join(User, User.id == ApiKey.user_id)
            .order_by(ApiKey.created_at.desc())
        )
        rows = result.all()

    return [
        {
            "id": str(k.id),
            "name": k.name,
            "key_prefix": k.key_prefix,
            "expires_at": k.expires_at.isoformat() if k.expires_at else None,
            "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
            "is_revoked": k.is_revoked,
            "created_at": k.created_at.isoformat(),
            "user_id": str(k.user_id),
            "username": username,
            "request_class": k.request_class,
            "max_role": k.max_role,
            "scopes": k.scopes,
            "parent_key_id": str(k.parent_key_id) if k.parent_key_id else None,
        }
        for k, username in rows
    ]


@router.delete("/api-keys/revoked")
async def purge_revoked_api_keys(
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Permanently delete every revoked API key across all users.

    Requires: system_admin.

    Returns:
        ``{ deleted: int }`` — number of keys removed.
    """
    from sqlalchemy import delete

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    async with AsyncSessionLocal() as session:
        result = await session.execute(delete(ApiKey).where(ApiKey.is_revoked.is_(True)))
        await session.commit()

    deleted = result.rowcount or 0
    logger.info("api_keys_revoked_purged_by_admin", admin=caller.username, deleted=deleted)
    return {"deleted": deleted}


@router.post("/api-keys/reassign")
async def reassign_api_keys(
    body: ReassignApiKeysRequest,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Reassign one or more API keys to a different owner (bulk action).

    Requires: system_admin. Keys may belong to different source users; each is
    moved to ``target_user_id``. Keys already owned by the target are skipped.
    Partial failures (bad/unknown id) are reported per key rather than failing
    the whole batch.

    Returns:
        ``{ reassigned: int, skipped: int, failed: [{ id, error }] }``
    """
    from sqlalchemy import select, update

    from ocabra.core.api_key_tree import descendant_ids
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    try:
        target_uuid = uuid.UUID(body.target_user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Target user not found") from exc

    reassigned = 0
    skipped = 0
    failed: list[dict] = []

    async with AsyncSessionLocal() as session:
        target = (
            await session.execute(select(User).where(User.id == target_uuid))
        ).scalar_one_or_none()
        if target is None:
            raise HTTPException(status_code=404, detail="Target user not found")

        for raw_id in body.key_ids:
            try:
                key_uuid = uuid.UUID(raw_id)
            except ValueError:
                failed.append({"id": raw_id, "error": "invalid id"})
                continue
            key = (
                await session.execute(select(ApiKey).where(ApiKey.id == key_uuid))
            ).scalar_one_or_none()
            if key is None:
                failed.append({"id": raw_id, "error": "not found"})
                continue
            if key.user_id == target_uuid:
                skipped += 1
                continue
            key.user_id = target_uuid
            # Its subtree moves with it; and it stops hanging from a parent
            # that stays with the previous owner.
            subtree = await descendant_ids(session, key.id)
            if subtree:
                await session.execute(
                    update(ApiKey).where(ApiKey.id.in_(subtree)).values(user_id=target_uuid)
                )
            if key.parent_key_id is not None:
                parent = await session.get(ApiKey, key.parent_key_id)
                if parent is None or parent.user_id != target_uuid:
                    key.parent_key_id = None
            reassigned += 1

        await session.commit()

    logger.info(
        "api_keys_reassigned_by_admin",
        admin=caller.username,
        target_user_id=str(target_uuid),
        target_username=target.username,
        reassigned=reassigned,
        skipped=skipped,
        failed=len(failed),
    )
    return {"reassigned": reassigned, "skipped": skipped, "failed": failed}


@router.patch("/users/{user_id}/keys/{key_id}")
async def update_user_api_key(
    user_id: str,
    key_id: str,
    body: UpdateUserApiKeyRequest,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Change the request class, the role cap or the scopes of a user's API key.

    Requires: system_admin (with a session). A ``background`` key's requests
    yield to interactive traffic and never evict loaded models (503
    ``background_waiting`` with ``Retry-After`` when they have to wait).

    Args:
        user_id: UUID of the key's owner.
        key_id: UUID of the API key.
        body: ``{ request_class?, max_role?, scopes? }`` — ``request_class``
            is ``interactive`` or ``background``; ``max_role`` caps the key's
            role below its owner's (``null`` removes the cap); ``scopes``
            replaces the key's scopes (``null`` removes the restriction, see
            ``GET /ocabra/auth/scopes``). Omitted fields are left unchanged.

    Returns:
        ``{ id, name, key_prefix, request_class, max_role, scopes }``

    Raises:
        HTTP 400: If ``max_role`` is above the owner's role or ``scopes`` is
            invalid.
        HTTP 403: If called with an API key.
        HTTP 404: If the key does not exist or does not belong to the user.
    """
    from sqlalchemy import select

    from ocabra.api._deps_auth import check_key_max_role, require_session
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    require_session(caller)
    scopes_given = "scopes" in body.model_fields_set
    scopes = _validated_scopes(body.scopes) if scopes_given else None
    try:
        parsed_user_id = uuid.UUID(user_id)
        parsed_key_id = uuid.UUID(key_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Key not found") from exc

    async with AsyncSessionLocal() as session:
        api_key = (
            await session.execute(
                select(ApiKey).where(ApiKey.id == parsed_key_id, ApiKey.user_id == parsed_user_id)
            )
        ).scalar_one_or_none()
        if api_key is None:
            raise HTTPException(status_code=404, detail="Key not found")
        if "max_role" in body.model_fields_set:
            owner = await session.get(User, parsed_user_id)
            check_key_max_role(body.max_role, owner.role if owner else "user")
            api_key.max_role = body.max_role
        if body.request_class is not None:
            api_key.request_class = body.request_class
        if scopes_given:
            api_key.scopes = scopes
        await session.commit()
        result = {
            "id": str(api_key.id),
            "name": api_key.name,
            "key_prefix": api_key.key_prefix,
            "request_class": api_key.request_class,
            "max_role": api_key.max_role,
            "scopes": api_key.scopes,
            "parent_key_id": str(api_key.parent_key_id) if api_key.parent_key_id else None,
        }

    logger.info(
        "user_api_key_updated_by_admin",
        target_user_id=user_id,
        key_id=key_id,
        request_class=api_key.request_class,
        max_role=result["max_role"],
        scopes=api_key.scopes,
        by=caller.username,
    )
    return result


@router.delete("/users/{user_id}/keys/{key_id}", status_code=204)
async def revoke_user_api_key(
    user_id: str,
    key_id: str,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> None:
    """Revoke a specific API key belonging to a user.

    Requires: system_admin

    Args:
        user_id: UUID of the target user.
        key_id: UUID of the API key to revoke.

    Raises:
        HTTP 404: If the user or key does not exist or the key does not belong to the user.
    """
    from sqlalchemy import select

    from ocabra.core.api_key_tree import revoke_key_tree
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    try:
        parsed_user_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    try:
        parsed_key_id = uuid.UUID(key_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Key not found") from exc

    async with AsyncSessionLocal() as session:
        user_check = await session.execute(select(User).where(User.id == parsed_user_id))
        if user_check.scalar_one_or_none() is None:
            raise HTTPException(status_code=404, detail="User not found")

        result = await session.execute(
            select(ApiKey).where(
                ApiKey.id == parsed_key_id,
                ApiKey.user_id == parsed_user_id,
            )
        )
        api_key = result.scalar_one_or_none()
        if api_key is None:
            raise HTTPException(status_code=404, detail="Key not found")

        # Revoking a key revokes every key that hangs from it.
        revoked = await revoke_key_tree(session, api_key.id)
        await session.commit()

    logger.info(
        "user_api_key_revoked",
        target_user_id=user_id,
        key_id=key_id,
        revoked=revoked,
        by=caller.username,
    )


class CreateUserApiKeyRequest(BaseModel):
    name: str
    expires_in_days: int | None = None
    # Deprecated compatibility input; permissions belong to the target user.
    group_id: str | None = None
    # «interactive» or «background» (core/background_requests.py).
    request_class: Literal["interactive", "background"] = "interactive"
    # Tope de rol de la clave (null = el del usuario); nunca por encima de él.
    max_role: Literal["user", "model_manager", "system_admin"] | None = None
    # What the key may call (core/api_key_scopes.py); null = everything the
    # owner's role allows.
    scopes: list[str] | None = None


class UpdateUserApiKeyRequest(BaseModel):
    # Omitted fields are left unchanged; ``max_role``/``scopes`` present and
    # null remove the cap / the restriction.
    request_class: Literal["interactive", "background"] | None = None
    max_role: Literal["user", "model_manager", "system_admin"] | None = None
    scopes: list[str] | None = None


def _validated_scopes(scopes: list[str] | None) -> list[str] | None:
    """Normalised scopes, or 400 for an unknown scope / malformed rule."""
    from ocabra.core.api_key_scopes import ScopeError, normalize_scopes

    try:
        return normalize_scopes(scopes)
    except ScopeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/users/{user_id}/keys", status_code=201)
async def create_user_api_key(
    user_id: str,
    body: CreateUserApiKeyRequest,
    caller: Annotated[UserContext, Depends(require_role("system_admin"))],
) -> dict:
    """Create an API key for a specific user (admin only).

    Requires: system_admin

    Args:
        user_id: UUID of the target user.
        body: { name, expires_in_days?, request_class?, max_role?, scopes? } —
            ``request_class`` is ``interactive`` (default) or ``background``;
            ``max_role`` caps the key's role below the user's (null = the
            user's role); ``scopes`` limits what the key may call (null =
            everything the role allows; see ``GET /ocabra/auth/scopes``).

    Returns:
        { id, name, keyPrefix, key, expiresAt, createdAt, groupId, requestClass,
        maxRole, scopes }
        The raw key is shown only once.

    Raises:
        HTTP 400: If ``max_role`` is above the user's role or ``scopes`` is
            invalid.
        HTTP 404: If the user does not exist.
    """
    import secrets

    from sqlalchemy import select

    from ocabra.api._deps_auth import check_key_max_role, require_session
    from ocabra.core.auth_manager import hash_api_key
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey, User

    require_session(caller)  # a leaked admin key must not mint keys (SEG-19)
    scopes = _validated_scopes(body.scopes)

    try:
        parsed_id = uuid.UUID(user_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="User not found") from exc

    async with AsyncSessionLocal() as session:
        target = (
            await session.execute(select(User).where(User.id == parsed_id))
        ).scalar_one_or_none()
        if target is None:
            raise HTTPException(status_code=404, detail="User not found")
        check_key_max_role(body.max_role, target.role)

        raw_key = f"sk-ocabra-{secrets.token_urlsafe(32)}"
        prefix = raw_key[:16]
        key_hash = hash_api_key(raw_key)

        expires_at = None
        if body.expires_in_days:
            from datetime import timedelta

            expires_at = datetime.now(UTC) + timedelta(days=body.expires_in_days)

        api_key = ApiKey(
            user_id=parsed_id,
            name=body.name,
            key_hash=key_hash,
            key_prefix=prefix,
            expires_at=expires_at,
            group_id=None,
            request_class=body.request_class,
            max_role=body.max_role,
            scopes=scopes,
        )
        session.add(api_key)
        await session.commit()
        await session.refresh(api_key)

    logger.info(
        "user_api_key_created_by_admin",
        target_user_id=user_id,
        key_name=body.name,
        by=caller.username,
    )
    return {
        "id": str(api_key.id),
        "name": api_key.name,
        "keyPrefix": api_key.key_prefix,
        "key": raw_key,
        "expiresAt": api_key.expires_at.isoformat() if api_key.expires_at else None,
        "createdAt": api_key.created_at.isoformat(),
        "groupId": str(api_key.group_id) if api_key.group_id else None,
        "requestClass": api_key.request_class,
        "maxRole": api_key.max_role,
        "scopes": api_key.scopes,
        "parent_key_id": str(api_key.parent_key_id) if api_key.parent_key_id else None,
    }
