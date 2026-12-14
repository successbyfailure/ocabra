"""Auth endpoints: login, logout, me, refresh, password change, own API keys."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from ocabra.api._deps_auth import UserContext, check_key_max_role, require_role
from ocabra.core import access_log

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["auth"])


# ── Request / response schemas ────────────────────────────────────────────────


class LoginRequest(BaseModel):
    username: str
    password: str
    remember: bool = False


class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str


#: Longest expiry of a key created with another key (Coder asks for 30).
MAX_KEY_CREATED_KEY_DAYS = 90


#: Class of the requests a key makes (``core/background_requests.py``):
#: ``background`` yields to interactive traffic and never evicts models.
RequestClass = Literal["interactive", "background"]
RoleName = Literal["user", "model_manager", "system_admin"]


class CreateApiKeyRequest(BaseModel):
    name: str
    expires_in_days: int | None = None
    # Deprecated input kept so older clients do not fail validation. API keys
    # always inherit the owning user's groups.
    group_id: str | None = None
    request_class: RequestClass = "interactive"
    # Tope de rol de la clave (null = el del dueño). Nunca por encima del de
    # quien la crea.
    max_role: RoleName | None = None
    # What the key may call (core/api_key_scopes.py); null = everything the
    # owner's role allows.
    scopes: list[str] | None = None


class UpdateApiKeyRequest(BaseModel):
    # Omitted fields are left unchanged; ``max_role``/``scopes`` present and
    # null remove the cap / the restriction.
    request_class: RequestClass | None = None
    max_role: RoleName | None = None
    scopes: list[str] | None = None


def resolve_new_key_scopes(requested: list[str] | None, creator: UserContext) -> list[str] | None:
    """Validated scopes for a key being created or edited by ``creator``.

    400 for an invalid list. A key created with a scoped key cannot get more
    than the creating key: without explicit scopes it inherits them (except
    ``keys:manage``, which is never inherited), and wider ones are refused
    with 403.
    """
    from ocabra.core.api_key_scopes import ScopeError, normalize_scopes, scopes_within
    from ocabra.core.api_key_tree import inherited_scopes

    try:
        scopes = normalize_scopes(requested)
    except ScopeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    parent = creator.key_scopes if creator.via_api_key else None
    if parent is None:
        return scopes
    if scopes is None:
        # Inherit the creating key's scopes, but never keys:manage: a child
        # must be granted the right to mint keys on purpose.
        return inherited_scopes(parent)
    if not scopes_within(scopes, parent):
        raise HTTPException(
            status_code=403,
            detail="A key cannot grant scopes beyond those of the key that creates it.",
        )
    return scopes


# ── Helper ────────────────────────────────────────────────────────────────────


def api_key_dict(k) -> dict:
    """Public view of an API key row (never the raw key or its hash)."""
    return {
        "id": str(k.id),
        "name": k.name,
        "key_prefix": k.key_prefix,
        "expires_at": k.expires_at.isoformat() if k.expires_at else None,
        "last_used_at": k.last_used_at.isoformat() if k.last_used_at else None,
        "is_revoked": k.is_revoked,
        "created_at": k.created_at.isoformat() if k.created_at else None,
        "request_class": k.request_class,
        "max_role": k.max_role,
        "scopes": k.scopes,
        "parent_key_id": str(k.parent_key_id) if k.parent_key_id else None,
        # «oidc_exchange» for keys from POST /ocabra/auth/oidc/token-exchange.
        "origin": k.origin,
    }


def _is_https(request: Request | None) -> bool:
    """Whether the browser reached us over HTTPS.

    TLS ends at the front proxy, so the api only sees plain HTTP; Caddy passes
    on ``X-Forwarded-Proto`` from the trusted front proxy and sets it itself
    for everyone else, so it cannot be forged from outside. At worst a forged
    value marks the forger's own cookie ``Secure``.
    """
    if request is None:
        return False
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return proto == "https" or request.url.scheme == "https"


def _set_session_cookie(
    response: Response, token: str, remember: bool, request: Request | None = None
) -> None:
    """Attach the ``ocabra_session`` cookie to *response*.

    ``Secure`` when ``USE_HTTPS`` is on or the request came over HTTPS (SEG-20):
    a plain-HTTP LAN login keeps working, an HTTPS one never sends the cookie
    in clear.
    """
    from ocabra.config import settings

    if remember:
        max_age = settings.jwt_remember_days * 86400
    else:
        max_age = settings.jwt_ttl_hours * 3600

    response.set_cookie(
        key="ocabra_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.use_https or _is_https(request),
        max_age=max_age,
        path="/",
        domain=settings.auth_cookie_domain or None,
    )


def _delete_session_cookie(response: Response) -> None:
    """Delete the ``ocabra_session`` cookie using the configured domain when set."""
    from ocabra.config import settings

    response.delete_cookie(
        "ocabra_session",
        path="/",
        domain=settings.auth_cookie_domain or None,
    )


# ── Endpoints ─────────────────────────────────────────────────────────────────


@router.post(
    "/auth/login",
    summary="Login",
    description=(
        "Authenticate with **username or email** + password and receive a "
        "session cookie plus access token. The ``username`` field accepts "
        "either the account's username or its email address; emails are "
        "matched case-insensitively."
    ),
    responses={
        401: {"description": "Invalid credentials or inactive account"},
        429: {"description": "Too many failed attempts; see Retry-After"},
    },
)
async def login(body: LoginRequest, request: Request, response: Response) -> dict:
    """Authenticate a user (by username or email) and issue a session cookie.

    Args:
        body: ``{ username, password, remember }`` — ``username`` accepts the
            account's username or its email address.

    Returns:
        ``{ user: { id, username, email, role, created_at } }``

    Raises:
        HTTP 401: If credentials are invalid or the account is inactive.
        HTTP 429: After too many failed attempts for this username or client
            IP (see :mod:`ocabra.core.login_guard`), with ``Retry-After``.
    """
    from sqlalchemy import func, or_, select

    from ocabra.core import login_guard
    from ocabra.core.auth_manager import (
        burn_password_check,
        create_access_token,
        password_problem,
        verify_password_async,
    )
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    identifier = (body.username or "").strip()
    # Caddy sets X-Real-IP to the real client; the API port is not published,
    # so the header cannot be forged from outside.
    client_ip = request.headers.get("x-real-ip") or (
        request.client.host if request.client else None
    )

    # The gateway of the interactive services forwards its logins here with
    # the client's real IP; the access log says where the login came from.
    via = "gateway" if request.headers.get("x-ocabra-login-via") == "gateway" else "panel"

    def log_access(event: str, status: int, user_id: Any = None) -> None:
        access_log.record(
            source=via,
            event=event,
            user_id=user_id,
            username=identifier,
            client_ip=client_ip,
            method="POST",
            path="/ocabra/auth/login",
            status=status,
            user_agent=request.headers.get("user-agent"),
        )

    retry_after = await login_guard.blocked_for_seconds(identifier, client_ip)
    if retry_after is not None:
        logger.warning("auth_login_throttled", username=identifier[:80], ip=client_ip)
        log_access("login_failed", 429)
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts; try again later",
            headers={"Retry-After": str(retry_after)},
        )

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(User).where(
                or_(
                    User.username == identifier,
                    func.lower(User.email) == identifier.lower(),
                )
            )
        )
        user: User | None = result.scalar_one_or_none()

    if user is None or not user.is_active:
        # Same cost as a real check, so timing does not reveal valid usernames.
        await burn_password_check(body.password)
        await login_guard.record_failure(identifier, client_ip)
        log_access("login_failed", 401)
        raise HTTPException(status_code=401, detail="Invalid username or password")

    if not await verify_password_async(body.password, user.hashed_password):
        await login_guard.record_failure(identifier, client_ip)
        log_access("login_failed", 401, user.id)
        raise HTTPException(status_code=401, detail="Invalid username or password")

    await login_guard.clear_user(identifier)
    log_access("login", 200, user.id)
    if password_problem(body.password, user.username):
        # The account works, but its password is the default, too short or
        # its own username. Logged on every login until it is changed.
        logger.warning("auth_login_weak_password", username=user.username, role=user.role)

    token = create_access_token(
        user_id=str(user.id),
        role=user.role,
        remember=body.remember,
    )
    _set_session_cookie(response, token, remember=body.remember, request=request)

    logger.info(
        "auth_login_success", username=user.username, role=user.role, https=_is_https(request)
    )

    return {
        "access_token": token,
        "user": {
            "id": str(user.id),
            "username": user.username,
            "email": user.email,
            "role": user.role,
            "created_at": user.created_at.isoformat(),
        },
    }


@router.post(
    "/auth/logout",
    summary="Logout",
    description="Invalidate the current session by deleting the cookie and revoking the JWT.",
)
async def logout(
    response: Response,
    request: Request,
) -> dict:
    """Invalidate the current session.

    Deletes the ``ocabra_session`` cookie.  If a valid JWT is present its
    ``jti`` is added to the Redis revocation list with a TTL equal to the
    token's remaining lifetime.

    Returns:
        ``{ "ok": true, end_session_url? }`` — ``end_session_url`` only for a
        session opened with the OIDC provider: send the browser there to also
        close the provider's session (it comes back to ``/login``).
    """
    from ocabra.core.auth_manager import AuthError, decode_access_token

    cookie_token = request.cookies.get("ocabra_session")
    logged_out_user: Any = None
    end_session: str | None = None
    if cookie_token:
        try:
            payload = decode_access_token(cookie_token)
            logged_out_user = payload.get("sub")
            if payload.get("idp") == "oidc":
                end_session = await _oidc_end_session(request)
            jti = payload.get("jti")
            exp = payload.get("exp")
            if jti and exp:
                ttl = int(exp - datetime.now(UTC).timestamp())
                if ttl > 0:
                    try:
                        from ocabra.redis_client import get_redis

                        redis = await get_redis()
                        await redis.setex(f"jwt_revoked:{jti}", ttl, "1")
                    except Exception as exc:
                        logger.warning("auth_logout_redis_revoke_failed", error=str(exc))
        except AuthError:
            pass  # Expired/invalid token — nothing to revoke.

    _delete_session_cookie(response)
    access_log.record(
        source="gateway" if request.headers.get("x-ocabra-login-via") == "gateway" else "panel",
        event="logout",
        user_id=logged_out_user,
        client_ip=request.headers.get("x-real-ip")
        or (request.client.host if request.client else None),
        method="POST",
        path="/ocabra/auth/logout",
        status=200,
        user_agent=request.headers.get("user-agent"),
    )
    # A session opened with the OIDC provider also ends there if the panel
    # sends the browser to ``end_session_url`` (otherwise the next «sign in
    # with …» would log straight back in).
    return {"ok": True, **({"end_session_url": end_session} if end_session else {})}


async def _oidc_end_session(request: Request) -> str | None:
    from ocabra.config import settings
    from ocabra.core import oidc

    if not oidc.is_enabled():
        return None
    base = (settings.public_url or str(request.base_url)).rstrip("/")
    return await oidc.end_session_url(base + "/login")


@router.get(
    "/auth/me",
    summary="Get current user",
    description="Return the profile of the currently authenticated user.",
    responses={401: {"description": "Not authenticated"}},
)
async def me(
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> dict:
    """Return the currently authenticated user's profile.

    Returns:
        ``{ id, username, email, role, created_at }``

    Raises:
        HTTP 401: If the caller is not authenticated.
    """
    from sqlalchemy import select

    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.id == user.user_id))
        db_user: User | None = result.scalar_one_or_none()

    if db_user is None:
        raise HTTPException(status_code=404, detail="User not found")

    return {
        "id": str(db_user.id),
        "username": db_user.username,
        "email": db_user.email,
        "role": db_user.role,
        "created_at": db_user.created_at.isoformat(),
        # Linked to the OIDC provider (the panel offers to link it otherwise).
        "oidc_linked": bool(db_user.oidc_subject),
        # Only when called with an API key: its scopes (null = unrestricted).
        **(
            {
                "key_scopes": user.key_scopes,
                "key_id": user.api_key_id,
                "parent_key_id": user.api_key_parent_id,
            }
            if user.via_api_key
            else {}
        ),
    }


@router.get(
    "/auth/scopes",
    summary="List API key scopes",
    description=(
        "Catalogue of named scopes an API key can be limited to, plus the syntax of endpoint rules."
    ),
    responses={401: {"description": "Not authenticated"}},
)
async def list_api_key_scopes(
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> dict:
    """Return the scopes an API key can be restricted to.

    Returns:
        ``{ scopes: [{ id, label, description }], presets: { name: [scope] },
        endpoint_rule: str }`` — ``endpoint_rule`` explains the
        ``"METHOD /path"`` form for arbitrary endpoints.

    Raises:
        HTTP 401: If the caller is not authenticated.
    """
    from ocabra.core.api_key_scopes import METHODS, PRESETS, catalog

    return {
        "scopes": catalog(),
        "presets": {k: list(v) for k, v in PRESETS.items()},
        "endpoint_rule": (
            f"'METHOD /path' or 'METHOD /path/*' (path and below); METHOD in "
            f"{', '.join(METHODS)} or *; path under /v1, /api or /ocabra"
        ),
    }


@router.put(
    "/auth/password",
    summary="Change own password",
    description="Change the authenticated user's password. Requires the current password for verification.",
    responses={
        400: {"description": "Current password is incorrect"},
        401: {"description": "Not authenticated"},
    },
)
async def change_password(
    body: PasswordChangeRequest,
    request: Request,
    response: Response,
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> dict:
    """Change the authenticated user's own password.

    Every other session of the user stops working (SEG-19); the one making the
    change gets a fresh cookie, so it stays signed in. API keys are not
    revoked: they belong to integrations, revoke them one by one if needed.

    Args:
        body: ``{ current_password, new_password }``

    Returns:
        ``{ "ok": true }``

    Raises:
        HTTP 400: If *current_password* is incorrect, or *new_password* fails
            the password policy (8+ characters, not a known default, not the
            username).
        HTTP 401: If the caller is not authenticated.
    """
    from sqlalchemy import select

    from ocabra.core.auth_manager import (
        create_access_token,
        hash_password_async,
        password_problem,
        verify_password_async,
    )
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import User

    async with AsyncSessionLocal() as session:
        result = await session.execute(select(User).where(User.id == user.user_id))
        db_user: User | None = result.scalar_one_or_none()
        if db_user is None:
            raise HTTPException(status_code=404, detail="User not found")

        if not await verify_password_async(body.current_password, db_user.hashed_password):
            raise HTTPException(status_code=400, detail="Current password is incorrect")

        problem = password_problem(body.new_password, db_user.username)
        if problem:
            raise HTTPException(status_code=400, detail=problem)

        now = datetime.now(UTC)
        db_user.hashed_password = await hash_password_async(body.new_password)
        db_user.updated_at = now
        db_user.sessions_valid_after = now
        await session.commit()
        role = db_user.role

    if request.cookies.get("ocabra_session"):
        remember = _session_was_remembered(request.cookies["ocabra_session"])
        token = create_access_token(user_id=str(user.user_id), role=role, remember=remember)
        _set_session_cookie(response, token, remember=remember, request=request)

    logger.info("auth_password_changed", username=user.username)
    return {"ok": True}


def _session_was_remembered(token: str) -> bool:
    """Whether the current session had the long ("remember me") lifetime."""
    from ocabra.config import settings
    from ocabra.core.auth_manager import AuthError, decode_access_token

    try:
        payload = decode_access_token(token)
    except AuthError:
        return False
    lifetime = float(payload.get("exp", 0)) - float(payload.get("iat", 0))
    return lifetime > settings.jwt_ttl_hours * 3600 + 60


@router.get(
    "/auth/keys",
    summary="List own API keys",
    description=(
        "With a panel session: every API key of the authenticated user. With an API key: "
        "only the keys that hang from it (its descendants), never the user's other keys. "
        "Newest first."
    ),
    responses={401: {"description": "Not authenticated"}},
)
async def list_api_keys(
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> list[dict]:
    """List the authenticated user's own API keys.

    Called with an API key, only that key's descendants are returned (keys it
    created, and the keys those created…), so an integrator sees its own keys
    and nothing else. A descendant key needs the ``keys:manage`` scope.

    Returns:
        List of ``{ id, name, key_prefix, expires_at, last_used_at, is_revoked,
        created_at, request_class, max_role, scopes, parent_key_id }`` —
        ``parent_key_id`` is the key that created it (null for keys made from
        the panel).

    Raises:
        HTTP 401: If the caller is not authenticated.
        HTTP 403: A descendant key without ``keys:manage``.
    """
    from sqlalchemy import select

    from ocabra.core.api_key_tree import descendant_ids, require_key_management
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    require_key_management(user)
    async with AsyncSessionLocal() as session:
        query = select(ApiKey).where(ApiKey.user_id == user.user_id)
        if user.via_api_key:
            ids = await descendant_ids(session, user.api_key_id) if user.api_key_id else []
            if not ids:
                return []
            query = query.where(ApiKey.id.in_(ids))
        result = await session.execute(query.order_by(ApiKey.created_at.desc()))
        keys = result.scalars().all()

    return [api_key_dict(k) for k in keys]


@router.post(
    "/auth/keys",
    status_code=201,
    summary="Create API key",
    description=(
        "Generate a new API key for the authenticated user. "
        "The raw key is returned only once in the response and cannot be recovered."
    ),
    responses={401: {"description": "Not authenticated"}},
)
async def create_api_key(
    body: CreateApiKeyRequest,
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> dict:
    """Create a new API key for the authenticated user.

    The ``key`` field in the response is the only time the raw value is
    returned.  It is not stored and cannot be recovered.

    Args:
        body: ``{ name, expires_in_days, request_class, max_role, scopes }`` —
            ``expires_in_days=null`` means no expiry; ``request_class`` is
            ``interactive`` (default) or ``background`` (yields to interactive
            traffic, never evicts models; 503 ``background_waiting`` +
            ``Retry-After`` when it has to wait); ``max_role`` caps the key's
            permissions (``user`` / ``model_manager`` / ``system_admin``; null =
            the owner's role); ``scopes`` limits what the key may call (named
            scopes such as ``read`` or ``chat``, or ``"METHOD /path"`` rules;
            see ``GET /ocabra/auth/scopes``) — null means everything the role
            allows. A key created with another key never gets more than the
            creating key: neither a higher role nor wider scopes, and it
            becomes its child (``parent_key_id``): revoking the creating key
            revokes it too, and it never expires after the creating key. A
            child created without ``scopes`` inherits the creating key's
            scopes except ``keys:manage``; ask for ``keys:manage`` explicitly
            if the child must manage keys itself.

    Returns:
        ``{ id, name, key_prefix, expires_at, key, group_id, request_class,
        max_role, scopes, parent_key_id }``

    Raises:
        HTTP 400: If ``max_role`` is above the caller's role, or ``scopes`` has
            an unknown scope or a malformed rule.
        HTTP 401: If the caller is not authenticated.
        HTTP 403: If a key tries to create a key wider than itself, or a
            descendant key without ``keys:manage`` tries to create one.
    """
    from ocabra.core.api_key_tree import require_key_management
    from ocabra.core.auth_manager import generate_api_key
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    require_key_management(user)
    # A key may create keys (Coder makes one per workspace this way), but only
    # ones that expire: a leaked key must not leave permanent replacements
    # behind (SEG-19).
    if user.via_api_key and not (
        body.expires_in_days is not None and 0 < body.expires_in_days <= MAX_KEY_CREATED_KEY_DAYS
    ):
        raise HTTPException(
            status_code=403,
            detail=(
                "An API key can only create keys that expire within "
                f"{MAX_KEY_CREATED_KEY_DAYS} days (set expires_in_days). "
                "Keys without expiry need a signed-in session."
            ),
        )

    check_key_max_role(body.max_role, user.role)
    max_role = body.max_role
    if user.via_api_key and max_role is None:
        # user.role ya es el rol efectivo de la clave que crea: la nueva no
        # puede saltarse su tope.
        max_role = user.role
    scopes = resolve_new_key_scopes(body.scopes, user)

    now = datetime.now(UTC)
    expires_at = None
    if body.expires_in_days is not None:
        expires_at = now + timedelta(days=body.expires_in_days)

    raw_key, key_hash, prefix = generate_api_key()
    parent_key_id = None

    async with AsyncSessionLocal() as session:
        if user.via_api_key and user.api_key_id:
            parent = await session.get(ApiKey, uuid.UUID(user.api_key_id))
            if parent is None or parent.is_revoked:
                raise HTTPException(status_code=401, detail="API key no longer valid")
            parent_key_id = parent.id
            # A child never outlives its parent.
            if parent.expires_at is not None and (
                expires_at is None or expires_at > parent.expires_at
            ):
                expires_at = parent.expires_at
        api_key = ApiKey(
            user_id=user.user_id,
            name=body.name,
            key_hash=key_hash,
            key_prefix=prefix,
            expires_at=expires_at,
            # API keys inherit the owner's groups. ``group_id`` is retained in
            # the database only for compatibility with historical rows.
            group_id=None,
            request_class=body.request_class,
            max_role=max_role,
            scopes=scopes,
            parent_key_id=parent_key_id,
        )
        session.add(api_key)
        await session.commit()
        await session.refresh(api_key)

    logger.info(
        "auth_api_key_created",
        username=user.username,
        key_prefix=prefix,
        parent_key_id=str(parent_key_id) if parent_key_id else None,
    )

    return {
        "id": str(api_key.id),
        "name": api_key.name,
        "key_prefix": api_key.key_prefix,
        "expires_at": api_key.expires_at.isoformat() if api_key.expires_at else None,
        "key": raw_key,
        "group_id": str(api_key.group_id) if api_key.group_id else None,
        "request_class": api_key.request_class,
        "max_role": api_key.max_role,
        "scopes": api_key.scopes,
        "parent_key_id": str(api_key.parent_key_id) if api_key.parent_key_id else None,
    }


@router.delete(
    "/auth/keys/revoked",
    summary="Delete own revoked API keys",
    description=(
        "Permanently remove the authenticated user's revoked API keys. With an API key, only "
        "its own revoked descendants."
    ),
    responses={401: {"description": "Not authenticated"}},
)
async def purge_own_revoked_api_keys(
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> dict:
    """Hard-delete every revoked API key owned by the caller.

    With an API key only its revoked descendants are deleted (needs
    ``keys:manage`` for a descendant key).

    Returns:
        ``{ deleted: int }`` — number of keys removed.
    """
    from sqlalchemy import delete

    from ocabra.core.api_key_tree import descendant_ids, require_key_management
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    require_key_management(user)
    async with AsyncSessionLocal() as session:
        query = delete(ApiKey).where(
            ApiKey.user_id == user.user_id,
            ApiKey.is_revoked.is_(True),
        )
        if user.via_api_key:
            ids = await descendant_ids(session, user.api_key_id) if user.api_key_id else []
            if not ids:
                return {"deleted": 0}
            query = query.where(ApiKey.id.in_(ids))
        result = await session.execute(query)
        await session.commit()
    return {"deleted": result.rowcount or 0}


@router.patch(
    "/auth/keys/{key_id}",
    summary="Update API key",
    description=(
        "Change the request class (interactive or background), the role cap or the scopes of "
        "one of the authenticated user's API keys. Needs a signed-in session."
    ),
    responses={
        401: {"description": "Not authenticated"},
        403: {"description": "Called with an API key instead of a session"},
        404: {"description": "Key not found or does not belong to the caller"},
    },
)
async def update_api_key(
    key_id: str,
    body: UpdateApiKeyRequest,
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> dict:
    """Change the ``request_class``, the role cap or the ``scopes`` of one of
    the caller's own API keys.

    A ``background`` key's requests yield to interactive traffic and never
    evict loaded models (they get 503 ``background_waiting`` with
    ``Retry-After`` when they have to wait). Needs a session: a key must not
    be able to reclassify itself.

    Args:
        key_id: UUID of the API key.
        body: ``{ request_class?, max_role?, scopes? }`` — ``request_class``
            is ``interactive`` or ``background``; ``max_role`` caps the key's
            role (``null`` removes the cap); ``scopes`` replaces the key's
            scopes (``null`` removes the restriction). Omitted fields are left
            unchanged.

    Returns:
        ``{ id, name, key_prefix, request_class, max_role, scopes }``

    Raises:
        HTTP 400: If ``max_role`` is above the caller's role or ``scopes`` is
            invalid.
        HTTP 401: If the caller is not authenticated.
        HTTP 403: If called with an API key.
        HTTP 404: If the key does not exist or does not belong to the caller.
    """
    from sqlalchemy import select

    from ocabra.api._deps_auth import require_session
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    require_session(user)
    check_key_max_role(body.max_role, user.role)
    scopes_given = "scopes" in body.model_fields_set
    scopes = resolve_new_key_scopes(body.scopes, user) if scopes_given else None
    try:
        parsed_key_id = uuid.UUID(key_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Key not found") from exc

    async with AsyncSessionLocal() as session:
        api_key = (
            await session.execute(
                select(ApiKey).where(ApiKey.id == parsed_key_id, ApiKey.user_id == user.user_id)
            )
        ).scalar_one_or_none()
        if api_key is None:
            raise HTTPException(status_code=404, detail="Key not found")
        if body.request_class is not None:
            api_key.request_class = body.request_class
        if "max_role" in body.model_fields_set:
            api_key.max_role = body.max_role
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
        "auth_api_key_updated",
        username=user.username,
        key_id=key_id,
        request_class=api_key.request_class,
        scopes=api_key.scopes,
    )
    return result


@router.delete(
    "/auth/keys/{key_id}",
    status_code=204,
    summary="Revoke API key",
    description=(
        "Revoke one of the authenticated user's API keys and every key that hangs from it. "
        "With an API key, only the calling key itself or one of its descendants can be revoked."
    ),
    responses={
        401: {"description": "Not authenticated"},
        403: {"description": "Descendant key without the keys:manage scope"},
        404: {"description": "Key not found or out of the caller's reach"},
    },
)
async def revoke_api_key(
    key_id: str,
    user: Annotated[UserContext, Depends(require_role("user"))],
) -> None:
    """Revoke one of the authenticated user's own API keys, in cascade.

    Revoking a key revokes all its descendants (the keys it created, and so
    on). With an API key the target must be the calling key itself or one of
    its descendants; anything else answers 404, as if it did not exist.

    Args:
        key_id: UUID of the API key to revoke.

    Raises:
        HTTP 401: If the caller is not authenticated.
        HTTP 403: A descendant key without ``keys:manage`` revoking a key
            other than itself.
        HTTP 404: If the key does not exist, does not belong to the caller or
            (with an API key) is neither the calling key nor a descendant.
    """
    from sqlalchemy import select

    from ocabra.core.api_key_tree import descendant_ids, require_key_management, revoke_key_tree
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    try:
        parsed_key_id = uuid.UUID(key_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Key not found") from exc

    async with AsyncSessionLocal() as session:
        result = await session.execute(
            select(ApiKey).where(
                ApiKey.id == parsed_key_id,
                ApiKey.user_id == user.user_id,
            )
        )
        api_key: ApiKey | None = result.scalar_one_or_none()
        if api_key is None:
            raise HTTPException(status_code=404, detail="Key not found")
        if user.via_api_key and str(api_key.id) != user.api_key_id:
            # Revoking itself is always allowed; anything else is managing keys.
            require_key_management(user)
            reach = await descendant_ids(session, user.api_key_id) if user.api_key_id else []
            if api_key.id not in reach:
                raise HTTPException(status_code=404, detail="Key not found")

        revoked = await revoke_key_tree(session, api_key.id)
        await session.commit()

    logger.info(
        "auth_api_key_revoked",
        username=user.username,
        key_id=key_id,
        revoked=revoked,
        via_api_key=user.via_api_key,
    )
