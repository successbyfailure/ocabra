"""FastAPI dependencies for authentication and authorization."""

from __future__ import annotations

import hmac
import secrets
import uuid as _uuid
from dataclasses import dataclass, field

import structlog
from fastapi import Depends, HTTPException, Request
from sqlalchemy import select

logger = structlog.get_logger(__name__)

# Role hierarchy: higher value = more permissions.
ROLE_HIERARCHY: dict[str, int] = {
    "user": 0,
    "model_manager": 1,
    "system_admin": 2,
}

ALL_MODELS_ACCESS = "*"


def effective_role(owner_role: str, max_role: str | None) -> str:
    """Rol con el que actúa una clave: el de su dueño, rebajado a ``max_role``
    si la clave tiene tope (nunca lo sube)."""
    if max_role is None or max_role not in ROLE_HIERARCHY:
        return owner_role
    if ROLE_HIERARCHY.get(owner_role, -1) <= ROLE_HIERARCHY[max_role]:
        return owner_role
    return max_role


def check_key_max_role(max_role: str | None, ceiling: str) -> None:
    """400 si se pide para una clave un tope por encima de ``ceiling`` (el rol
    del dueño, o el rol efectivo de la clave que la crea)."""
    if max_role is not None and ROLE_HIERARCHY.get(max_role, 99) > ROLE_HIERARCHY.get(ceiling, -1):
        raise HTTPException(
            status_code=400,
            detail=f"A key cannot have more permissions than '{ceiling}'",
        )


@dataclass
class UserContext:
    """Resolved identity of the caller for the current request.

    Attributes:
        user_id: UUID string of the authenticated user, or ``None`` for anonymous.
        username: Display name, or ``None`` for anonymous.
        role: One of ``"user"``, ``"model_manager"``, ``"system_admin"``.
        group_ids: List of group UUID strings the user belongs to.
        accessible_model_ids: Set of model IDs accessible to the user.
            An empty set means **all models** (applies only to admins).
        is_anonymous: True when the caller has no credentials.
        request_class: ``"interactive"`` or ``"background"`` (API key only).
        is_admin: Shortcut for ``role == "system_admin"``.
    """

    user_id: str | None
    username: str | None
    role: str
    group_ids: list[str] = field(default_factory=list)
    accessible_model_ids: set[str] = field(default_factory=set)
    is_anonymous: bool = False
    key_group_id: str | None = None  # group_id from the API key used for this request
    api_key_name: str | None = None  # name/label of the API key used
    via_api_key: bool = False  # authenticated with an API key (not a session)
    # «interactive» or «background», from the API key (sessions are always
    # interactive). See core/background_requests.py.
    request_class: str = "interactive"
    # Scopes of the API key used (core/api_key_scopes.py); ``None`` = no
    # restriction beyond the role (sessions, anonymous, unscoped keys).
    key_scopes: list[str] | None = None
    # Id of the API key used and of the key that created it
    # (core/api_key_tree.py); ``None`` for sessions and for root keys.
    api_key_id: str | None = None
    api_key_parent_id: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "system_admin"

    def can_access_model(self, *model_ids: str | None) -> bool:
        """Return whether this identity may use any supplied model/profile id."""
        if self.is_admin or ALL_MODELS_ACCESS in self.accessible_model_ids:
            return True
        return any(model_id in self.accessible_model_ids for model_id in model_ids if model_id)


# ── Internal helpers ──────────────────────────────────────────────────────────


async def _build_anonymous_context(session) -> UserContext:
    """Build a UserContext for an unauthenticated caller.

    Anonymous users implicitly belong to the ``default`` group.  If the default
    group has at least one model assigned, only those models are accessible.
    If the default group is empty (no models explicitly assigned), all models
    are accessible — preserving the pre-auth open-access behaviour for
    deployments that have disabled API-key requirements without configuring
    model restrictions.
    """
    from ocabra.db.auth import Group, GroupModel

    # Single query: fetch default group id and all its model_ids at once.
    rows = await session.execute(
        select(Group.id, GroupModel.model_id)
        .outerjoin(GroupModel, GroupModel.group_id == Group.id)
        .where(Group.is_default.is_(True))
    )
    default_group_id: _uuid.UUID | None = None
    model_ids: set[str] = set()
    for group_id, model_id in rows:
        default_group_id = group_id
        if model_id is not None:
            model_ids.add(model_id)

    group_ids = [str(default_group_id)] if default_group_id else []
    model_ids = await _expand_model_grants(model_ids, session)

    # Empty set means "all models" (unrestricted) — used when the default
    # group has no explicit model assignments.
    return UserContext(
        user_id=None,
        username=None,
        role="user",
        group_ids=group_ids,
        accessible_model_ids=model_ids,  # empty = no models accessible (default group has none assigned)
        is_anonymous=True,
    )


async def _resolve_jwt_cookie(token: str, session) -> UserContext | None:
    """Try to resolve a UserContext from a JWT cookie value.

    Returns ``None`` if the token is invalid (caller should treat as no-auth).
    """
    from ocabra.core.auth_manager import AuthError, decode_access_token
    from ocabra.db.auth import User, UserGroup

    try:
        payload = decode_access_token(token)
    except AuthError as exc:
        logger.debug("auth_jwt_invalid", reason=str(exc))
        return None

    user_id: str = payload.get("sub", "")
    if not user_id:
        return None

    # Check Redis revocation list.
    try:
        from ocabra.redis_client import get_redis

        redis = await get_redis()
        jti = payload.get("jti", "")
        if jti and await redis.exists(f"jwt_revoked:{jti}"):
            logger.debug("auth_jwt_revoked", jti=jti)
            return None
    except Exception as exc:
        logger.warning("auth_redis_revocation_check_failed", error=str(exc))

    # Load user from DB.
    result = await session.execute(select(User).where(User.id == user_id))
    user: User | None = result.scalar_one_or_none()
    if user is None or not user.is_active:
        return None
    if session_predates(payload, user.sessions_valid_after):
        logger.debug("auth_jwt_before_password_change", user_id=user_id)
        return None

    group_result = await session.execute(
        select(UserGroup.group_id).where(UserGroup.user_id == user.id)
    )
    group_ids = [str(gid) for gid in group_result.scalars().all()]

    accessible = await _fetch_accessible_models(user.role, group_ids, session)

    return UserContext(
        user_id=str(user.id),
        username=user.username,
        role=user.role,
        group_ids=group_ids,
        accessible_model_ids=accessible,
        is_anonymous=False,
    )


def session_predates(payload: dict, valid_after) -> bool:
    """Whether a JWT was issued before ``valid_after`` (SEG-19).

    ``iat`` has whole seconds, so ``valid_after`` is compared truncated to the
    second: a token issued in the same second as the change is kept (that is
    the new session the change itself hands out).
    """
    if valid_after is None:
        return False
    iat = payload.get("iat")
    if not isinstance(iat, int | float):
        return True  # no issue time: cannot prove it is newer
    return int(iat) < int(valid_after.timestamp())


def require_session(user: UserContext) -> None:
    """403 for a request authenticated with an API key (SEG-19).

    Used where a leaked key must not be able to perpetuate itself, e.g.
    creating more keys.
    """
    if user.via_api_key:
        raise HTTPException(
            status_code=403,
            detail="This action needs a signed-in session, not an API key.",
        )


async def _resolve_api_key(raw_key: str, session) -> UserContext | None:
    """Try to resolve a UserContext from a raw API key value.

    Updates ``last_used_at`` on the key row on success.

    Returns ``None`` if the key is invalid, revoked, or expired.
    """
    from datetime import UTC, datetime

    from sqlalchemy.orm import joinedload

    from ocabra.core.auth_manager import hash_api_key
    from ocabra.db.auth import ApiKey, User, UserGroup

    key_hash = hash_api_key(raw_key)
    now = datetime.now(UTC)

    # Single query: load ApiKey with its User in one round-trip.
    result = await session.execute(
        select(ApiKey)
        .options(joinedload(ApiKey.user))
        .where(
            ApiKey.key_hash == key_hash,
            ApiKey.is_revoked.is_(False),
            (ApiKey.expires_at.is_(None)) | (ApiKey.expires_at > now),
        )
    )
    api_key: ApiKey | None = result.scalar_one_or_none()
    if api_key is None:
        return None

    user: User | None = api_key.user
    if user is None or not user.is_active:
        return None

    # Update last_used_at (fire-and-forget; don't fail request on error).
    try:
        api_key.last_used_at = now
        await session.commit()
    except Exception as exc:
        logger.warning("auth_api_key_last_used_update_failed", error=str(exc))
        await session.rollback()

    group_result = await session.execute(
        select(UserGroup.group_id).where(UserGroup.user_id == user.id)
    )
    group_ids = [str(gid) for gid in group_result.scalars().all()]

    role = effective_role(user.role, getattr(api_key, "max_role", None))
    accessible = await _fetch_accessible_models(role, group_ids, session)

    key_group_id = str(api_key.group_id) if api_key.group_id is not None else None

    return UserContext(
        user_id=str(user.id),
        username=user.username,
        role=role,
        group_ids=group_ids,
        accessible_model_ids=accessible,
        is_anonymous=False,
        key_group_id=key_group_id,
        api_key_name=api_key.name,
        via_api_key=True,
        request_class=getattr(api_key, "request_class", None) or "interactive",
        key_scopes=getattr(api_key, "scopes", None),
        api_key_id=str(api_key.id),
        api_key_parent_id=(
            str(api_key.parent_key_id) if getattr(api_key, "parent_key_id", None) else None
        ),
    )


def enforce_key_scopes(ctx: UserContext, method: str, path: str) -> None:
    """403 ``insufficient_scope`` if the caller's API key does not cover the call.

    Sessions and unscoped keys pass. Runs before any role check, so a scoped
    admin key is limited to its scopes too.
    """
    from ocabra.core.api_key_scopes import scopes_allow

    if ctx.key_scopes is None or scopes_allow(ctx.key_scopes, method, path):
        return
    logger.info(
        "auth_api_key_scope_denied",
        api_key_name=ctx.api_key_name,
        username=ctx.username,
        method=method,
        path=path,
    )
    raise HTTPException(
        status_code=403,
        detail={
            "error": {
                "message": (
                    f"This API key's scopes do not allow {method.upper()} {path}. "
                    f"Key scopes: {', '.join(ctx.key_scopes) or '(none)'}."
                ),
                "type": "permission_error",
                "param": None,
                "code": "insufficient_scope",
            }
        },
    )


async def _expand_model_grants(granted: set[str], session) -> set[str]:
    """Widen ``group_models`` grants from logical models to everything they own.

    ``group_models`` stores model keys (``gemma4:26b``), router profile ids and
    the odd standalone profile. A request can name the same model in several
    ways — its public profile, a hidden variant pinned to another backend
    (``gemma4:26b-ollama``), a deployment id (``ollama/gemma4:26b``) or a
    compatibility alias — and every ``can_access_model`` site checks only the
    names it has at hand. Granting the model therefore grants all of those, so
    the checks stay simple and a backend switch never changes who can use what.
    Granting a single profile (e.g. only a ``-diarized`` variant) still grants
    only that profile.
    """
    if not granted or ALL_MODELS_ACCESS in granted:
        return granted
    from ocabra.db.model_config import ModelConfig, ModelProfile, ModelProfileAlias

    keys = set(
        (
            await session.execute(
                select(ModelConfig.model_key).where(
                    (ModelConfig.model_key.in_(granted)) | (ModelConfig.model_id.in_(granted))
                )
            )
        ).scalars()
    )
    if not keys:
        return granted
    expanded = set(granted) | keys
    deployments = set(
        (
            await session.execute(
                select(ModelConfig.model_id).where(ModelConfig.model_key.in_(keys))
            )
        ).scalars()
    )
    expanded |= deployments
    profile_ids = set(
        (
            await session.execute(
                select(ModelProfile.profile_id).where(ModelProfile.base_model_id.in_(deployments))
            )
        ).scalars()
    )
    expanded |= profile_ids
    if profile_ids:
        expanded |= set(
            (
                await session.execute(
                    select(ModelProfileAlias.alias_id).where(
                        ModelProfileAlias.profile_id.in_(profile_ids)
                    )
                )
            ).scalars()
        )
    return expanded


async def _fetch_accessible_models(role: str, group_ids: list[str], session) -> set[str]:
    """Return the set of accessible model IDs.

    Admins receive an empty set; callers must check ``user.is_admin`` to grant
    unrestricted access — an empty set for non-admins means *no models accessible*.
    Regular users receive the union of model IDs across their groups **plus**
    the models assigned to the default group (``Group.is_default = True``).
    The default group represents "implicit access for every user" — matching
    the UI label and the anonymous-context resolver above. Without this,
    federation api-keys (which only sit in their own group) never saw models
    that the operator had only attached to the default group.
    """
    if role == "system_admin":
        return set()

    from ocabra.db.auth import Group, GroupModel

    parsed_ids: list[_uuid.UUID] = []
    for gid in group_ids:
        try:
            parsed_ids.append(_uuid.UUID(gid))
        except ValueError:
            pass

    if parsed_ids:
        all_models_group = await session.execute(
            select(Group.id)
            .where(
                Group.id.in_(parsed_ids),
                Group.grants_all_models.is_(True),
            )
            .limit(1)
        )
        if all_models_group.scalar_one_or_none() is not None:
            return {ALL_MODELS_ACCESS}

    # Always fetch the default group's models — these apply to every non-admin
    # user, even when the user has no other group memberships.
    default_models_result = await session.execute(
        select(GroupModel.model_id)
        .join(Group, Group.id == GroupModel.group_id)
        .where(Group.is_default.is_(True))
    )
    accessible: set[str] = set(default_models_result.scalars().all())

    if parsed_ids:
        explicit_result = await session.execute(
            select(GroupModel.model_id).where(GroupModel.group_id.in_(parsed_ids))
        )
        accessible.update(explicit_result.scalars().all())

    return await _expand_model_grants(accessible, session)


# ── Public dependencies ───────────────────────────────────────────────────────


#: Token of in-process calls (the batch processor calling this same app over
#: ASGI): fresh per process, never configured nor sent anywhere else.
INTERNAL_TOKEN = secrets.token_urlsafe(32)
INTERNAL_TOKEN_HEADER = "X-Ocabra-Internal-Token"


async def _impersonated_context(user_id: str, request: Request) -> UserContext | None:
    """The identity of active user ``user_id``, or ``None``."""
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User, UserGroup

    try:
        uid = _uuid.UUID(user_id)
    except ValueError:
        return None
    try:
        async with AsyncSessionLocal() as session:
            user = (await session.execute(select(User).where(User.id == uid))).scalar_one_or_none()
            if user is None or not user.is_active:
                return None
            group_ids = [
                str(gid)
                for gid in (
                    await session.execute(
                        select(UserGroup.group_id).where(UserGroup.user_id == user.id)
                    )
                )
                .scalars()
                .all()
            ]
            accessible = await _fetch_accessible_models(user.role, group_ids, session)
    except Exception as exc:  # noqa: BLE001 - unknown is not available
        logger.warning("auth_impersonate_failed", error=str(exc))
        return None
    return UserContext(
        user_id=str(user.id),
        username=user.username,
        role=user.role,
        group_ids=group_ids,
        accessible_model_ids=accessible,
        is_anonymous=False,
        api_key_name=request.headers.get("X-Internal-Key-Name") or None,
    )


async def get_current_user(request: Request) -> UserContext:
    """Resolve the calling user from the current request.

    Resolution order:
    0. ``X-Ocabra-Internal-Token`` (in-process batch calls; may impersonate).
    1. ``X-Gateway-Token`` header (companion services; model_manager, no impersonation).
    2. Cookie ``ocabra_session`` (dashboard / browser).
    3. ``Authorization: Bearer`` header — an API key (JWTs only travel in the
       cookie; a JWT here is rejected as an invalid key).
    4. Anonymous context if auth is not required by server settings.

    Raises:
        HTTPException 401: If credentials are present but invalid, or if no
            credentials are provided when the server requires them.
    """
    from ocabra.config import settings
    from ocabra.database import AsyncSessionLocal

    # 0a. In-process calls of this same api (the batch processor): the only
    # ones that may act as another user (``X-Internal-User-Id``). The token is
    # generated per process and never leaves it (INTERNAL_TOKEN).
    internal = request.headers.get(INTERNAL_TOKEN_HEADER, "")
    if internal and hmac.compare_digest(internal, INTERNAL_TOKEN):
        impersonate_id = request.headers.get("X-Internal-User-Id", "")
        ctx = await _impersonated_context(impersonate_id, request) if impersonate_id else None
        if ctx is None:
            # Never fall back to a broader identity: a batch whose owner was
            # deleted or disabled must not run as a service user.
            raise HTTPException(status_code=403, detail="Impersonated user not available")
        request.state.auth_user = ctx
        return ctx

    # 0b. Service token of the companion services (gateway, TRELLIS): a
    # model_manager identity, nothing more. Until 2026-11-17 it also accepted
    # X-Internal-User-Id, so anything holding this token (several containers
    # get it) could act as any user, admins included (SEG-09).
    gw_token = request.headers.get("X-Gateway-Token", "")
    if (
        gw_token
        and settings.gateway_service_token
        and hmac.compare_digest(gw_token, settings.gateway_service_token)
    ):
        if request.headers.get("X-Internal-User-Id"):
            logger.warning("auth_service_token_impersonation_refused")
        ctx = UserContext(
            user_id=None,
            username="__gateway__",
            role="model_manager",
            group_ids=[],
            accessible_model_ids=set(),
            is_anonymous=False,
        )
        request.state.auth_user = ctx
        return ctx

    async with AsyncSessionLocal() as session:
        # 1. JWT cookie
        cookie_token = request.cookies.get("ocabra_session")
        if cookie_token:
            ctx = await _resolve_jwt_cookie(cookie_token, session)
            if ctx is not None:
                request.state.auth_user = ctx
                return ctx
            # Cookie present but invalid → 401 (don't fall through to anonymous).
            raise HTTPException(status_code=401, detail="Session expired or invalid")

        # 2. Authorization header (Bearer API key)
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            raw_key = auth_header[len("Bearer ") :]
            ctx = await _resolve_api_key(raw_key, session)
            if ctx is not None:
                enforce_key_scopes(ctx, request.method, request.url.path)
                request.state.auth_user = ctx
                return ctx
            # Header present but key invalid → 401.
            raise HTTPException(status_code=401, detail="Invalid or expired API key")

        # 3. No credentials — check whether anonymous access is allowed.
        # Anonymous mode is allowed when BOTH require_api_key flags are false,
        # or when the request path is not under the protected API prefixes.
        path = request.url.path
        requires_key = (settings.require_api_key_openai and path.startswith("/v1/")) or (
            settings.require_api_key_ollama and path.startswith("/api/")
        )
        if requires_key:
            raise HTTPException(
                status_code=401,
                detail="Authentication required",
                headers={"WWW-Authenticate": "Bearer"},
            )

        ctx = await _build_anonymous_context(session)
        request.state.auth_user = ctx
        return ctx


def require_role(min_role: str):
    """Dependency factory that enforces a minimum role.

    Usage::

        @router.get("/admin-only")
        async def admin_endpoint(user: UserContext = Depends(require_role("system_admin"))):
            ...

    Args:
        min_role: Minimum role required.  One of ``"user"``,
            ``"model_manager"``, or ``"system_admin"``.

    Returns:
        A FastAPI dependency that resolves to a :class:`UserContext`.

    Raises:
        HTTPException 401: If the caller is anonymous when a role is required.
        HTTPException 403: If the caller's role is below *min_role*.
    """

    async def _dependency(
        user: UserContext = Depends(get_current_user),
    ) -> UserContext:
        if user.is_anonymous:
            raise HTTPException(status_code=401, detail="Authentication required")
        caller_level = ROLE_HIERARCHY.get(user.role, -1)
        required_level = ROLE_HIERARCHY.get(min_role, 0)
        if caller_level < required_level:
            raise HTTPException(
                status_code=403,
                detail=f"Role '{min_role}' or higher required",
            )
        return user

    return _dependency


async def get_user_accessible_models(user: UserContext, session) -> set[str]:
    """Return the set of accessible model IDs for *user*.

    Admins receive an empty set which conventionally means *all models*.
    The result is already cached on the :class:`UserContext` object; this
    function exists as a named entry-point for other modules that need to
    re-query or override the cached value.

    Args:
        user: The resolved :class:`UserContext` for the caller.
        session: An active :class:`sqlalchemy.ext.asyncio.AsyncSession`.

    Returns:
        Set of model ID strings, or empty set for admins (= all access).
    """
    if user.is_admin:
        return set()
    return await _fetch_accessible_models(user.role, user.group_ids, session)
