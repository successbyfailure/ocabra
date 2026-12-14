"""OIDC endpoints: panel login with the provider and token exchange for integrators.

Optional (``OIDC_ENABLED``); the password login keeps working. See
``core/oidc.py`` (provider) and ``core/oidc_users.py`` (accounts).
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Literal
from urllib.parse import urlencode

import structlog
from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from ocabra.core import access_log

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["auth"])

#: Longest life of a key obtained by token exchange (same as a key made with a key).
MAX_EXCHANGE_KEY_DAYS = 90
DEFAULT_EXCHANGE_KEY_DAYS = 30
ACCESS_TOKEN_TYPE = "urn:ietf:params:oauth:token-type:access_token"
ISSUED_TOKEN_TYPE = "urn:ocabra:params:token-type:api-key"


def _client_ip(request: Request) -> str | None:
    return request.headers.get("x-real-ip") or (request.client.host if request.client else None)


def _base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip()
    host = request.headers.get("x-forwarded-host") or request.headers.get("host")
    if host:
        return f"{proto or request.url.scheme}://{host}"
    return str(request.base_url).rstrip("/")


def _require_enabled() -> None:
    from ocabra.core.oidc import is_enabled

    if not is_enabled():
        raise HTTPException(status_code=404, detail="OIDC login is not enabled")


async def _resolve(claims: dict):
    """``resolve_user`` with one retry if a concurrent first login won the race."""
    from sqlalchemy.exc import IntegrityError

    from ocabra.core.oidc_users import resolve_user
    from ocabra.database import AsyncSessionLocal

    for attempt in range(2):
        async with AsyncSessionLocal() as session:
            try:
                return await resolve_user(session, claims)
            except IntegrityError:
                await session.rollback()
                if attempt:
                    raise
    raise AssertionError("unreachable")


async def _link(user_id: str, claims: dict):
    from ocabra.core.oidc_users import link_identity
    from ocabra.database import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        return await link_identity(session, user_id, claims)


@router.get(
    "/auth/oidc/config",
    summary="OIDC login settings for the login page",
    description="Public. Whether «sign in with the provider» is offered and its button label.",
)
async def oidc_config() -> dict:
    """What the login page needs to offer the OIDC login.

    Returns:
        ``{ enabled: bool, label: str, login_url: str, password_login: true }`` —
        ``login_url`` is where the browser goes to start (accepts ``next`` and
        ``remember`` query parameters).
    """
    from ocabra.config import settings
    from ocabra.core.oidc import is_enabled

    return {
        "enabled": is_enabled(),
        "label": settings.oidc_button_label,
        "login_url": "/ocabra/auth/oidc/login",
        "password_login": True,
    }


@router.get(
    "/auth/oidc/login",
    summary="Start the OIDC login",
    description="Redirects the browser to the provider (authorization code + PKCE).",
    responses={302: {"description": "To the provider"}, 404: {"description": "OIDC disabled"}},
)
async def oidc_login(
    request: Request,
    next_path: str = Query("/", alias="next"),
    remember: bool = False,
    link: bool = False,
) -> Response:
    """Send the browser to the provider's login.

    Args:
        next: Panel path to land on afterwards (relative only; anything else
            becomes ``/``).
        remember: Long session ("remember me"), as in the password login.
        link: Link the **signed-in** user (panel session, not an API key) to
            the identity they sign in with at the provider — how an existing
            account is migrated when it cannot be linked automatically.
            Without a session, 302 to ``/login?oidc_error=session_required``.

    Returns:
        302 to the provider, with a short-lived HttpOnly cookie holding the
        signed state, nonce and PKCE verifier. If the provider cannot be
        reached, 302 to ``/login?oidc_error=provider_unreachable``.
    """
    from ocabra.config import settings
    from ocabra.core.oidc import (
        LOGIN_STATE_TTL_S,
        STATE_COOKIE,
        STATE_COOKIE_PATH,
        OidcError,
        build_login,
        redirect_uri,
    )

    _require_enabled()
    link_user_id = None
    if link:
        from ocabra.api._deps_auth import get_current_user

        try:
            current = await get_current_user(request)
        except HTTPException:
            current = None
        if current is None or current.is_anonymous or current.via_api_key or not current.user_id:
            return _to_login_page("session_required")
        link_user_id = current.user_id
    try:
        url, cookie = await build_login(
            redirect_uri(_base_url(request)), next_path, remember, link_user_id
        )
    except OidcError as exc:
        logger.warning("oidc_login_start_failed", code=exc.code, error=exc.message)
        return _to_login_page(exc.code)
    resp = RedirectResponse(url, status_code=302)
    from ocabra.api.internal.auth import _is_https

    resp.set_cookie(
        STATE_COOKIE,
        cookie,
        max_age=LOGIN_STATE_TTL_S,
        httponly=True,
        samesite="lax",
        secure=settings.use_https or _is_https(request),
        path=STATE_COOKIE_PATH,
    )
    return resp


def _to_login_page(code: str, path: str = "/login") -> RedirectResponse:
    from ocabra.core.oidc import STATE_COOKIE, STATE_COOKIE_PATH

    sep = "&" if "?" in path else "?"
    resp = RedirectResponse(f"{path}{sep}" + urlencode({"oidc_error": code}), status_code=302)
    resp.delete_cookie(STATE_COOKIE, path=STATE_COOKIE_PATH)
    return resp


@router.get(
    "/auth/oidc/callback",
    summary="OIDC login callback",
    description=(
        "Where the provider sends the browser back. Links or creates the oCabra account, "
        "sets the session cookie and redirects to the panel."
    ),
    responses={302: {"description": "To the panel, or /login?oidc_error=<code>"}},
)
async def oidc_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> Response:
    """Finish the OIDC login.

    The first time someone signs in, their existing oCabra account is found
    by verified email or username and linked («migrated»); otherwise one is
    created (``OIDC_AUTO_CREATE``). The role follows the provider when
    ``OIDC_SYNC_ROLE`` is on.

    Args:
        code: Authorization code from the provider.
        state: Must match the state of the login cookie.
        error: Set by the provider when the user cancelled or it failed.

    Returns:
        302 to the ``next`` path with the ``ocabra_session`` cookie, or to
        ``/login?oidc_error=<code>`` (``provider_error``, ``state_mismatch``,
        ``token_exchange_failed``, ``invalid_token``, ``not_a_member``,
        ``member_suspended``, ``account_conflict``, ``link_required``,
        ``account_disabled``, ``not_registered``, ``provider_unreachable``).
        A linking that fails goes back to its ``next`` path with
        ``?oidc_error=<code>``.
    """
    from ocabra.api.internal.auth import _set_session_cookie
    from ocabra.core.auth_manager import create_access_token
    from ocabra.core.oidc import (
        STATE_COOKIE,
        STATE_COOKIE_PATH,
        OidcError,
        exchange_code,
        read_login_state,
    )

    _require_enabled()
    ip = _client_ip(request)

    def log(event: str, status: int, user_id=None, username=None) -> None:
        access_log.record(
            source="oidc",
            event=event,
            user_id=user_id,
            username=username,
            client_ip=ip,
            method="GET",
            path="/ocabra/auth/oidc/callback",
            status=status,
            user_agent=request.headers.get("user-agent"),
        )

    login_state: dict = {}
    try:
        if error:
            raise OidcError("provider_error", f"Provider error: {error}")
        login_state = read_login_state(request.cookies.get(STATE_COOKIE), state)
        if not code:
            raise OidcError("provider_error", "No authorization code")
        claims = await exchange_code(code, login_state)
        if login_state.get("link_user_id"):
            user = await _link(login_state["link_user_id"], claims)
            how = "session"
        else:
            user, how = await _resolve(claims)
    except OidcError as exc:
        logger.warning("oidc_login_failed", code=exc.code, error=exc.message, ip=ip)
        log("login_failed", 401)
        if login_state.get("link_user_id"):
            # Linking from the panel: back to where it started, still signed in.
            return _to_login_page(exc.code, login_state.get("next") or "/")
        return _to_login_page(exc.code)

    remember = bool(login_state.get("remember"))
    token = create_access_token(user_id=str(user.id), role=user.role, remember=remember, idp="oidc")
    resp = RedirectResponse(login_state.get("next") or "/", status_code=302)
    resp.delete_cookie(STATE_COOKIE, path=STATE_COOKIE_PATH)
    _set_session_cookie(resp, token, remember=remember, request=request)
    log("login", 200, user.id, user.username)
    logger.info("oidc_login_success", username=user.username, role=user.role, how=how)
    return resp


class TokenExchangeRequest(BaseModel):
    # RFC 8693 names. ``subject_token`` is a provider access token whose
    # audience includes OIDC_EXCHANGE_AUDIENCE.
    subject_token: str
    subject_token_type: str = ACCESS_TOKEN_TYPE
    name: str | None = Field(default=None, max_length=200)
    scopes: list[str] | None = None
    expires_in_days: int = Field(default=DEFAULT_EXCHANGE_KEY_DAYS, ge=1, le=MAX_EXCHANGE_KEY_DAYS)
    request_class: Literal["interactive", "background"] = "interactive"
    # Revoke (in cascade) earlier exchanged keys of this user with the same name.
    revoke_previous: bool = False


@router.post(
    "/auth/oidc/token-exchange",
    status_code=201,
    summary="Exchange an OIDC access token for an API key",
    description=(
        "Token exchange for integrators (Fulcrum): a provider access token with audience "
        "OIDC_EXCHANGE_AUDIENCE becomes a root oCabra API key of that user, by default with "
        "keys:manage plus inference scopes, so it can create one child key per container."
    ),
    responses={
        400: {"description": "Invalid scopes or token type"},
        401: {"description": "Invalid, expired or wrong-audience token"},
        403: {"description": "Account disabled, unknown, in conflict, or client not allowed"},
        404: {"description": "OIDC or token exchange disabled"},
    },
)
async def oidc_token_exchange(body: TokenExchangeRequest, request: Request) -> dict:
    """Turn a provider access token into an oCabra API key.

    The token is validated (signature, issuer, expiry, ``aud`` containing
    ``OIDC_EXCHANGE_AUDIENCE`` and, if ``OIDC_EXCHANGE_ALLOWED_CLIENTS`` is
    set, ``azp`` in it). Its user is resolved like in the panel login
    (linked, migrated or created; role synced). The new key is a **root** key
    (no parent) with ``origin: "oidc_exchange"``.

    Args:
        body: ``{ subject_token, subject_token_type?, name?, scopes?,
            expires_in_days?, request_class?, revoke_previous? }`` — ``name``
            defaults to the token's ``azp`` (the client, e.g. ``fulcrum``);
            ``scopes`` defaults to ``keys:manage`` + the inference preset
            (``null`` is not accepted: a key from a token is always scoped);
            ``expires_in_days`` 1–90 (default 30); ``revoke_previous`` revokes
            this user's earlier exchanged keys with the same name, and their
            children.

    Returns:
        ``{ access_token, token_type: "Bearer", issued_token_type,
        expires_in, key: {id, name, key_prefix, expires_at, scopes,
        parent_key_id, origin, …}, user: {id, username, role}, revoked }``.
        ``access_token`` is the raw key, shown only once.

    Raises:
        HTTP 400: Unsupported ``subject_token_type`` or invalid ``scopes``.
        HTTP 401: The token is not valid for this audience.
        HTTP 403: Client not allowed, account disabled / in conflict / not
            registered.
        HTTP 404: OIDC or token exchange disabled.
    """
    from sqlalchemy import select

    from ocabra.api.internal.auth import api_key_dict
    from ocabra.config import settings
    from ocabra.core.api_key_scopes import KEYS_MANAGE, PRESETS, ScopeError, normalize_scopes
    from ocabra.core.api_key_tree import revoke_key_tree
    from ocabra.core.auth_manager import generate_api_key
    from ocabra.core.oidc import OidcError, split_setting, verify_token
    from ocabra.database import AsyncSessionLocal
    from ocabra.db.auth import ApiKey

    _require_enabled()
    audience = settings.oidc_exchange_audience.strip()
    if not audience:
        raise HTTPException(status_code=404, detail="Token exchange is not enabled")
    if body.subject_token_type != ACCESS_TOKEN_TYPE:
        raise HTTPException(
            status_code=400, detail=f"subject_token_type must be {ACCESS_TOKEN_TYPE}"
        )
    requested = body.scopes if body.scopes is not None else [KEYS_MANAGE, *PRESETS["inference"]]
    try:
        scopes = normalize_scopes(requested)
    except ScopeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    ip = _client_ip(request)
    try:
        claims = await verify_token(body.subject_token, audience=audience)
    except OidcError as exc:
        logger.info("oidc_token_exchange_rejected", code=exc.code, error=exc.message, ip=ip)
        raise HTTPException(
            status_code=503 if exc.code == "provider_unreachable" else 401,
            detail={"error": {"message": exc.message, "type": "invalid_token", "code": exc.code}},
        ) from exc
    client = str(claims.get("azp") or claims.get("client_id") or "")
    allowed = split_setting(settings.oidc_exchange_allowed_clients)
    if allowed and client not in allowed:
        raise HTTPException(
            status_code=403,
            detail={
                "error": {
                    "message": f"Client {client!r} may not exchange tokens",
                    "type": "permission_error",
                    "code": "client_not_allowed",
                }
            },
        )
    try:
        user, _how = await _resolve(claims)
    except OidcError as exc:
        raise HTTPException(
            status_code=403,
            detail={
                "error": {"message": exc.message, "type": "permission_error", "code": exc.code}
            },
        ) from exc

    name = (body.name or client or "oidc").strip() or "oidc"
    raw_key, key_hash, prefix = generate_api_key()
    expires_at = datetime.now(UTC) + timedelta(days=body.expires_in_days)
    revoked = 0
    async with AsyncSessionLocal() as session:
        if body.revoke_previous:
            previous = (
                await session.execute(
                    select(ApiKey.id).where(
                        ApiKey.user_id == user.id,
                        ApiKey.origin == "oidc_exchange",
                        ApiKey.name == name,
                        ApiKey.is_revoked.is_(False),
                    )
                )
            ).scalars()
            for key_id in list(previous):
                revoked += await revoke_key_tree(session, key_id)
        api_key = ApiKey(
            user_id=user.id,
            name=name,
            key_hash=key_hash,
            key_prefix=prefix,
            expires_at=expires_at,
            group_id=None,
            request_class=body.request_class,
            max_role=None,
            scopes=scopes,
            origin="oidc_exchange",
        )
        session.add(api_key)
        await session.commit()
        await session.refresh(api_key)

    access_log.record(
        source="oidc",
        event="action",
        user_id=user.id,
        username=user.username,
        client_ip=ip,
        method="POST",
        path="/ocabra/auth/oidc/token-exchange",
        status=201,
        user_agent=request.headers.get("user-agent"),
    )
    logger.info(
        "oidc_token_exchanged",
        username=user.username,
        client=client,
        key_prefix=prefix,
        revoked_previous=revoked,
    )
    return {
        "access_token": raw_key,
        "token_type": "Bearer",
        "issued_token_type": ISSUED_TOKEN_TYPE,
        "expires_in": int((expires_at - datetime.now(UTC)).total_seconds()),
        "key": api_key_dict(api_key),
        "user": {"id": str(user.id), "username": user.username, "role": user.role},
        "revoked": revoked,
    }
