"""OIDC provider client (Keycloak or any OpenID Connect provider).

What oCabra needs from the provider, and nothing more:

* **Discovery** (``<issuer>/.well-known/openid-configuration``) and the
  **JWKS**, fetched with httpx (never blocking the loop) and cached; an
  unknown ``kid`` refetches the keys once, so key rotation just works.
* **Authorization code + PKCE** for the panel login: :func:`build_login`
  makes the redirect and the signed state that travels in a short-lived
  cookie; :func:`exchange_code` swaps the code for tokens.
* **Token validation** (:func:`verify_token`): signature (asymmetric
  algorithms only), ``iss``, ``exp``/``nbf``, and the audience / nonce the
  caller asks for.
* **Role names** found in the claims (:func:`role_names`), which
  ``core/oidc_users.py`` maps to oCabra roles.

Configuration: ``OIDC_*`` in ``config.py``. Nothing here runs unless
``OIDC_ENABLED`` is true.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import structlog

from ocabra.config import settings

logger = structlog.get_logger(__name__)

#: Signing algorithms accepted in provider tokens. Never ``none`` nor HMAC
#: (an HMAC «key» from a JWKS would be public).
ALLOWED_ALGORITHMS = (
    "RS256",
    "RS384",
    "RS512",
    "PS256",
    "PS384",
    "PS512",
    "ES256",
    "ES384",
    "ES512",
)

#: Discovery and JWKS are refreshed after this long.
_CACHE_TTL_S = 3600.0
#: Lifetime of the login state cookie.
LOGIN_STATE_TTL_S = 600
STATE_COOKIE = "ocabra_oidc"
STATE_COOKIE_PATH = "/ocabra/auth/oidc"
CALLBACK_PATH = "/ocabra/auth/oidc/callback"
_LEEWAY_S = 60
#: An unknown ``kid`` refetches the JWKS at most this often.
_JWKS_MIN_REFETCH_S = 30.0


class OidcError(Exception):
    """Something failed talking to the provider or validating its tokens.

    ``code`` is a short machine-readable reason (shown to the panel as
    ``?oidc_error=<code>`` and in API errors).
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def is_enabled() -> bool:
    return bool(settings.oidc_enabled and settings.oidc_issuer.strip())


def issuer() -> str:
    return settings.oidc_issuer.strip().rstrip("/")


# ── Discovery and JWKS ────────────────────────────────────────────────────────


@dataclass
class _Cached:
    value: Any = None
    fetched_at: float = 0.0
    source: str = ""

    def fresh(self, source: str) -> bool:
        return (
            self.value is not None
            and self.source == source
            and time.monotonic() - self.fetched_at < _CACHE_TTL_S
        )


_metadata = _Cached()
_jwks = _Cached()


def _http_client() -> httpx.AsyncClient:
    """Client for the provider (tests replace it with a fake provider)."""
    return httpx.AsyncClient(timeout=settings.oidc_http_timeout_seconds)


def reset_cache() -> None:
    """Forget discovery and keys (tests, or after changing OIDC_ISSUER)."""
    _metadata.value = None
    _jwks.value = None


async def _get_json(url: str) -> dict:
    try:
        async with _http_client() as client:
            resp = await client.get(url, headers={"Accept": "application/json"})
            resp.raise_for_status()
            data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise OidcError("provider_unreachable", f"Cannot read {url}: {exc}") from exc
    if not isinstance(data, dict):
        raise OidcError("provider_unreachable", f"Unexpected answer from {url}")
    return data


async def metadata() -> dict:
    """The provider's discovery document (cached)."""
    iss = issuer()
    if _metadata.fresh(iss):
        return _metadata.value
    data = await _get_json(f"{iss}/.well-known/openid-configuration")
    if str(data.get("issuer", "")).rstrip("/") != iss:
        raise OidcError(
            "provider_misconfigured",
            f"Discovery says issuer {data.get('issuer')!r}, OIDC_ISSUER is {iss!r}",
        )
    for field in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        if not data.get(field):
            raise OidcError("provider_misconfigured", f"Discovery has no {field}")
    _metadata.value, _metadata.fetched_at, _metadata.source = data, time.monotonic(), iss
    return data


async def _signing_key(kid: str | None, alg: str):
    """Public key for ``kid`` from the JWKS, refetching once if unknown."""
    import jwt

    meta = await metadata()
    jwks_uri = meta["jwks_uri"]
    for attempt in range(2):
        if attempt and time.monotonic() - _jwks.fetched_at < _JWKS_MIN_REFETCH_S:
            # Unknown kid right after a fetch: do not let random kids (the
            # token exchange is public) turn into a flood of JWKS requests.
            break
        if attempt or not _jwks.fresh(jwks_uri):
            _jwks.value = await _get_json(jwks_uri)
            _jwks.fetched_at, _jwks.source = time.monotonic(), jwks_uri
        keys = [k for k in _jwks.value.get("keys", []) if isinstance(k, dict)]
        candidates = [
            k for k in keys if (kid is None or k.get("kid") == kid) and k.get("use", "sig") == "sig"
        ]
        if candidates:
            try:
                return jwt.PyJWK(candidates[0], algorithm=alg).key
            except Exception as exc:  # malformed key in the JWKS
                raise OidcError("invalid_token", f"Unusable signing key: {exc}") from exc
    raise OidcError("invalid_token", "Token signed with an unknown key")


async def verify_token(
    token: str,
    *,
    audience: str | None = None,
    nonce: str | None = None,
) -> dict:
    """Validate a provider JWT and return its claims.

    Args:
        token: The JWT (ID token or access token).
        audience: Required value in ``aud`` (``None`` = not checked; only for
            the access token that comes with an already validated ID token).
        nonce: Required ``nonce`` claim (ID token of the login flow).

    Raises:
        OidcError: ``invalid_token`` for any problem with the token.
    """
    import jwt

    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError as exc:
        raise OidcError("invalid_token", f"Malformed token: {exc}") from exc
    alg = header.get("alg")
    if alg not in ALLOWED_ALGORITHMS:
        raise OidcError("invalid_token", f"Token algorithm {alg!r} not accepted")
    key = await _signing_key(header.get("kid"), alg)
    try:
        claims = jwt.decode(
            token,
            key,
            algorithms=[alg],
            audience=audience,
            issuer=issuer(),
            leeway=_LEEWAY_S,
            options={
                "require": ["exp", "iat", "iss", "sub"],
                "verify_aud": audience is not None,
            },
        )
    except jwt.PyJWTError as exc:
        raise OidcError("invalid_token", f"Invalid token: {exc}") from exc
    if nonce is not None and not secrets.compare_digest(str(claims.get("nonce", "")), nonce):
        raise OidcError("invalid_token", "Token nonce does not match the login")
    return claims


# ── Login flow (authorization code + PKCE) ────────────────────────────────────


def redirect_uri(request_base_url: str) -> str:
    """Callback URL: OIDC_REDIRECT_URI, else PUBLIC_URL or the request's host."""
    if settings.oidc_redirect_uri.strip():
        return settings.oidc_redirect_uri.strip()
    base = (settings.public_url or request_base_url).rstrip("/")
    return base + CALLBACK_PATH


def safe_next(value: str | None) -> str:
    """Only same-site relative paths: no open redirects after login."""
    if not value or not value.startswith("/") or value.startswith("//") or "\\" in value:
        return "/"
    if any(ord(c) < 32 for c in value):
        return "/"
    return value


def _pkce_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


async def build_login(
    callback_url: str,
    next_path: str,
    remember: bool,
    link_user_id: str | None = None,
) -> tuple[str, str]:
    """Start a login (or, with ``link_user_id``, the linking of that signed-in
    user to their provider identity).

    Returns:
        ``(authorization_url, state_cookie)``: send the browser to the first
        and set the second as :data:`STATE_COOKIE` (HttpOnly, short-lived).
    """
    import jwt

    meta = await metadata()
    state = secrets.token_urlsafe(24)
    nonce = secrets.token_urlsafe(24)
    verifier = secrets.token_urlsafe(48)
    params = {
        "response_type": "code",
        "client_id": settings.oidc_client_id,
        "redirect_uri": callback_url,
        "scope": settings.oidc_scopes,
        "state": state,
        "nonce": nonce,
        "code_challenge": _pkce_challenge(verifier),
        "code_challenge_method": "S256",
    }
    sep = "&" if "?" in meta["authorization_endpoint"] else "?"
    url = meta["authorization_endpoint"] + sep + urlencode(params)
    now = int(time.time())
    cookie = jwt.encode(
        {
            "typ": "oidc_login",
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "next": safe_next(next_path),
            "remember": bool(remember),
            "redirect_uri": callback_url,
            "link_user_id": link_user_id,
            "iat": now,
            "exp": now + LOGIN_STATE_TTL_S,
        },
        settings.jwt_secret,
        algorithm="HS256",
    )
    return url, cookie


async def end_session_url(post_logout_redirect: str) -> str | None:
    """RP-initiated logout URL at the provider, or ``None`` if it has none."""
    try:
        meta = await metadata()
    except OidcError:
        return None
    endpoint = meta.get("end_session_endpoint")
    if not endpoint:
        return None
    params = {
        "client_id": settings.oidc_client_id,
        "post_logout_redirect_uri": post_logout_redirect,
    }
    return endpoint + ("&" if "?" in endpoint else "?") + urlencode(params)


def read_login_state(cookie: str | None, state: str | None) -> dict:
    """The login started by :func:`build_login`, checked against ``state``."""
    import jwt

    if not cookie or not state:
        raise OidcError("state_mismatch", "Login state missing or expired; start again")
    try:
        data = jwt.decode(cookie, settings.jwt_secret, algorithms=["HS256"])
    except jwt.PyJWTError as exc:
        raise OidcError("state_mismatch", "Login state missing or expired; start again") from exc
    if data.get("typ") != "oidc_login" or not secrets.compare_digest(
        str(data.get("state", "")), state
    ):
        raise OidcError("state_mismatch", "Login state does not match; start again")
    return data


async def exchange_code(code: str, login_state: dict) -> dict:
    """Swap the authorization code for tokens and validate them.

    Returns:
        The merged claims: ID token claims, plus the access token's (where
        Keycloak puts client roles) when it is a JWT from the same issuer.
    """
    meta = await metadata()
    form = {
        "grant_type": "authorization_code",
        "code": code,
        "redirect_uri": login_state["redirect_uri"],
        "client_id": settings.oidc_client_id,
        "code_verifier": login_state["verifier"],
    }
    if settings.oidc_client_secret:
        form["client_secret"] = settings.oidc_client_secret
    try:
        async with _http_client() as client:
            resp = await client.post(meta["token_endpoint"], data=form)
    except httpx.HTTPError as exc:
        raise OidcError("provider_unreachable", f"Token endpoint failed: {exc}") from exc
    if resp.status_code != 200:
        logger.warning("oidc_code_exchange_failed", status=resp.status_code, body=resp.text[:300])
        raise OidcError("token_exchange_failed", "The provider refused the login code")
    try:
        tokens = resp.json()
    except ValueError as exc:
        raise OidcError("token_exchange_failed", "Unexpected token response") from exc
    id_token = tokens.get("id_token")
    if not id_token:
        raise OidcError("token_exchange_failed", "No id_token (is 'openid' in OIDC_SCOPES?)")
    claims = await verify_token(
        id_token, audience=settings.oidc_client_id, nonce=login_state["nonce"]
    )
    access = tokens.get("access_token")
    if access and access.count(".") == 2:
        try:
            access_claims = await verify_token(access)
        except OidcError:
            access_claims = {}
        if access_claims.get("sub") == claims.get("sub"):
            claims = {**access_claims, **claims}
            # Roles may live in either token: keep both.
            for field in ("resource_access", "realm_access", "roles", "groups"):
                if field in access_claims and field not in claims:
                    claims[field] = access_claims[field]
    return claims


# ── Claims ────────────────────────────────────────────────────────────────────


def _dig(claims: dict, path: str) -> Any:
    node: Any = claims
    for part in path.split("."):
        if not isinstance(node, dict):
            return None
        node = node.get(part)
    return node


def role_claim_paths() -> list[str]:
    configured = [p.strip() for p in settings.oidc_roles_claim.split(",") if p.strip()]
    if configured:
        return configured
    return [f"resource_access.{settings.oidc_client_id}.roles"]


def role_names(claims: dict) -> set[str]:
    """Every role name found at the configured claim paths."""
    out: set[str] = set()
    for path in role_claim_paths():
        # A client id may contain dots: try the literal key too.
        value = _dig(claims, path)
        if value is None and path.startswith("resource_access."):
            client, _, rest = path[len("resource_access.") :].rpartition(".")
            value = (claims.get("resource_access") or {}).get(client, {}).get(rest)
        if isinstance(value, str):
            out.add(value)
        elif isinstance(value, list):
            out.update(str(v) for v in value)
    return out


def split_setting(value: str) -> set[str]:
    return {v.strip() for v in value.split(",") if v.strip()}
