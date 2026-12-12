"""oCabra Generation Services Gateway.

Listens on GATEWAY_PORT (default 9000). Routes incoming requests by Host header:
  - DIRECTORY_HOST → serves the directory page (all services overview)
  - known service host → transparent HTTP/WS proxy with on-demand startup
  - anything else → 404

Internal API endpoints (prefix /_gw/) are served for all hosts:
  GET  /_gw/status/{service_id}    — live service status (used by loading page JS)
  GET  /_gw/services               — list all services (used by directory page JS)
  POST /_gw/services/{id}/start    — start a service
  POST /_gw/services/{id}/unload   — stop/unload a service
  PATCH /_gw/services/{id}/enable  — enable or disable a service
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging

import audit
import httpx
from config import (
    AUTH_COOKIE_DOMAIN,
    DIRECTORY_HOST,
    GATEWAY_PORT,
    GATEWAY_SERVICE_TOKEN,
    OCABRA_API_URL,
    SERVICE_BY_HOST,
    STARTUP_TIMEOUT_S,
)
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pages import directory_page, disabled_page, loading_page, not_found_page
from proxy import proxy_http, proxy_websocket

logger = logging.getLogger("gateway")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.on_event("startup")
async def _start_audit() -> None:
    app.state.audit_task = asyncio.create_task(audit.flush_loop())


@app.on_event("shutdown")
async def _stop_audit() -> None:
    task = getattr(app.state, "audit_task", None)
    if task is not None:
        task.cancel()
    await audit.flush()


def _ip(conn: Request | WebSocket) -> str | None:
    return audit.client_ip(conn.headers, conn.client.host if conn.client else None)


def _api_identity_headers(conn: Request) -> dict[str, str]:
    """Headers telling the api the client's real IP (login throttling and the
    access log) and that the login came through the gateway."""
    headers = {"X-Ocabra-Login-Via": "gateway"}
    ip = _ip(conn)
    if ip:
        headers["X-Real-IP"] = ip
    ua = conn.headers.get("user-agent")
    if ua:
        headers["User-Agent"] = ua
    return headers

# ---------------------------------------------------------------------------
# Helpers — talk to the ocabra API
# ---------------------------------------------------------------------------

def _service_headers() -> dict:
    """Headers to authenticate gateway→ocabra internal calls."""
    if GATEWAY_SERVICE_TOKEN:
        return {"X-Gateway-Token": GATEWAY_SERVICE_TOKEN}
    return {}


def _derive_cookie_domain(hostname: str | None) -> str | None:
    """Return a shared parent domain for subdomain-wide auth cookies."""
    if AUTH_COOKIE_DOMAIN:
        return AUTH_COOKIE_DOMAIN
    if not hostname:
        return None
    host = hostname.strip().lower().rstrip(".")
    if not host or host == "localhost":
        return None
    try:
        ipaddress.ip_address(host)
        return None
    except ValueError:
        pass
    parts = host.split(".")
    if len(parts) < 3:
        return None
    return "." + ".".join(parts[-2:])


def _set_gateway_session_cookie(request: Request, response: JSONResponse, token: str) -> None:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    response.set_cookie(
        key="ocabra_session",
        value=token,
        httponly=True,
        samesite="lax",
        secure=proto == "https",
        path="/",
        domain=_derive_cookie_domain(request.url.hostname),
    )


def _clear_gateway_session_cookie(request: Request, response: JSONResponse) -> None:
    response.delete_cookie(
        "ocabra_session",
        path="/",
        domain=_derive_cookie_domain(request.url.hostname),
    )


async def _ocabra(method: str, path: str, **kwargs) -> httpx.Response:
    headers = kwargs.pop("headers", {})
    headers.update(_service_headers())
    async with httpx.AsyncClient(timeout=10.0) as client:
        return await client.request(method, f"{OCABRA_API_URL}{path}", headers=headers, **kwargs)


async def _get_service_state(service_id: str) -> dict | None:
    try:
        r = await _ocabra("GET", f"/ocabra/services/{service_id}")
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    return None


async def _start_service_bg(service_id: str) -> None:
    """Fire-and-forget: ask ocabra to start the container."""
    try:
        await _ocabra("POST", f"/ocabra/services/{service_id}/start")
    except Exception as exc:
        logger.warning("start_service_failed service=%s error=%s", service_id, exc)


async def _check_user_auth(request: Request) -> dict | None:
    """Validate user authentication by forwarding credentials to ocabra /ocabra/auth/me.

    Checks Authorization header (Bearer token) and ocabra_session cookie.
    Returns user dict on success, None on failure.
    """
    headers: dict[str, str] = {}
    auth = request.headers.get("authorization", "")
    if auth:
        headers["Authorization"] = auth
    cookie = request.cookies.get("ocabra_session", "")
    if cookie:
        headers["Cookie"] = f"ocabra_session={cookie}"
    if not headers:
        return None
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            # Send ONLY the user's credentials. Do NOT add X-Gateway-Token here:
            # ocabra's auth dependency prefers the service token over user
            # credentials, which would resolve the call as the impersonated
            # gateway user (user_id=None) and break /auth/me with 404.
            r = await client.get(
                f"{OCABRA_API_URL}/ocabra/auth/me",
                headers=headers,
            )
            if r.status_code == 200:
                return r.json()
    except Exception:
        pass
    return None


async def _require_gateway_user(request: Request) -> dict | None:
    return await _check_user_auth(request)


def _audit(
    conn: Request | WebSocket,
    event: str,
    user: dict | None,
    service_id: str | None,
    status: int | None,
) -> None:
    """One access-log entry (sent to the api in the background) and the same
    line in the container log."""
    ip = _ip(conn)
    method = getattr(conn, "method", "WS")
    path = conn.url.path + (f"?{conn.url.query}" if conn.url.query else "")
    username = (user or {}).get("username")
    logger.info(
        "access event=%s user=%s ip=%s service=%s %s %s -> %s",
        event, username or "-", ip or "-", service_id or "-", method, path[:200], status,
    )
    audit.record(
        event,
        user=user,
        ip=ip,
        method=method,
        path=path,
        service=service_id,
        status=status,
        user_agent=conn.headers.get("user-agent"),
    )


_ROLE_LEVEL = {"user": 0, "model_manager": 1, "system_admin": 2}


async def _require_gateway_manager(request: Request) -> JSONResponse | None:
    """``None`` if the caller may manage services, else the error response.

    The gateway calls the API with its service token (``model_manager``), so
    it has to enforce the caller's role itself: unloading or disabling a
    service cuts everyone using it, and the API reserves both to
    ``model_manager``. Starting stays open to any user on purpose — visiting a
    service starts it, that is the gateway's job.
    """
    user = await _check_user_auth(request)
    if user is None:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    if _ROLE_LEVEL.get(str(user.get("role")), -1) < _ROLE_LEVEL["model_manager"]:
        return JSONResponse({"detail": "Role 'model_manager' or higher required"}, status_code=403)
    return None


# ---------------------------------------------------------------------------
# Internal gateway API  (/_gw/*)
# ---------------------------------------------------------------------------

@app.post("/_gw/auth/login")
async def gw_auth_login(request: Request) -> JSONResponse:
    """Proxy login to the ocabra API and set the shared gateway session cookie."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Invalid JSON"}, status_code=400)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{OCABRA_API_URL}/ocabra/auth/login",
                json=body,
                headers=_api_identity_headers(request),
            )
        if r.status_code == 200:
            data = r.json()
            response = JSONResponse(
                {
                    "access_token": data.get("access_token", ""),
                    "user": data.get("user", {}),
                }
            )
            token = data.get("access_token", "")
            if token:
                _set_gateway_session_cookie(request, response, token)
            return response
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=502)


@app.get("/_gw/auth/me")
async def gw_auth_me(request: Request) -> JSONResponse:
    user = await _require_gateway_user(request)
    if user is None:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return JSONResponse(user)


@app.post("/_gw/auth/logout")
async def gw_auth_logout(request: Request) -> JSONResponse:
    headers: dict[str, str] = _api_identity_headers(request)
    auth = request.headers.get("authorization", "")
    if auth:
        headers["Authorization"] = auth
    cookie = request.cookies.get("ocabra_session", "")
    if cookie:
        headers["Cookie"] = f"ocabra_session={cookie}"
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(f"{OCABRA_API_URL}/ocabra/auth/logout", headers=headers)
    except Exception:
        pass
    response = JSONResponse({"ok": True})
    _clear_gateway_session_cookie(request, response)
    return response


@app.get("/_gw/status/{service_id}")
async def gw_status(service_id: str, request: Request) -> JSONResponse:
    """Return live state of a service. Used by the loading page to poll.

    Calls POST /refresh so the response reflects the real health of the container
    immediately — no need to wait for the 30-second background health loop.
    """
    if await _require_gateway_user(request) is None:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    try:
        r = await _ocabra("POST", f"/ocabra/services/{service_id}/refresh")
        if r.status_code == 200:
            state = r.json()
            return JSONResponse({
                "service_alive": state.get("service_alive", False),
                "status":        state.get("status", "unknown"),
                "detail":        state.get("detail"),
                "enabled":       state.get("enabled", True),
            })
    except Exception:
        pass
    return JSONResponse({"service_alive": False, "status": "unknown", "detail": "ocabra unreachable"})


@app.get("/_gw/services")
async def gw_list_services(request: Request) -> JSONResponse:
    """Return state of all generation services. Used by the directory page."""
    if await _require_gateway_user(request) is None:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    try:
        r = await _ocabra("GET", "/ocabra/services")
        if r.status_code == 200:
            return JSONResponse(r.json())
    except Exception as exc:
        logger.warning("list_services_failed error=%s", exc)
    return JSONResponse([])


@app.post("/_gw/services/{service_id}/start")
async def gw_start(service_id: str, request: Request) -> JSONResponse:
    user = await _require_gateway_user(request)
    if user is None:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    try:
        r = await _ocabra("POST", f"/ocabra/services/{service_id}/start")
        _audit(request, "service_start", user, service_id, r.status_code)
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=502)


@app.post("/_gw/services/{service_id}/unload")
async def gw_unload(service_id: str, request: Request) -> JSONResponse:
    if (denied := await _require_gateway_manager(request)) is not None:
        return denied
    try:
        r = await _ocabra("POST", f"/ocabra/services/{service_id}/unload")
        _audit(request, "action", await _check_user_auth(request), service_id, r.status_code)
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=502)


@app.patch("/_gw/services/{service_id}/enable")
async def gw_enable(service_id: str, request: Request) -> JSONResponse:
    if (denied := await _require_gateway_manager(request)) is not None:
        return denied
    body = await request.json()
    try:
        r = await _ocabra("PATCH", f"/ocabra/services/{service_id}", json={"enabled": body.get("enabled", True)})
        _audit(request, "action", await _check_user_auth(request), service_id, r.status_code)
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as exc:
        return JSONResponse({"detail": str(exc)}, status_code=502)


# ---------------------------------------------------------------------------
# WebSocket catch-all
# ---------------------------------------------------------------------------

@app.websocket("/{path:path}")
async def ws_catch_all(websocket: WebSocket, path: str) -> None:
    host = websocket.headers.get("host", "").split(":")[0].lower()
    service = SERVICE_BY_HOST.get(host)

    if service is None:
        await websocket.close(code=4004, reason="Unknown host")
        return

    # Auth check for WebSocket: verify cookie from upgrade headers
    cookie = websocket.cookies.get("ocabra_session", "")
    ws_user: dict | None = None
    if cookie:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                # User-context check: only the user's cookie, no X-Gateway-Token
                # (the service token outranks user creds in ocabra's auth dep).
                r = await client.get(
                    f"{OCABRA_API_URL}/ocabra/auth/me",
                    headers={"Cookie": f"ocabra_session={cookie}"},
                )
                if r.status_code != 200:
                    _audit(websocket, "denied", None, service["service_id"], r.status_code)
                    await websocket.close(code=4401, reason="Unauthorized")
                    return
                ws_user = r.json()
        except Exception:
            pass  # If API unreachable, allow (same as HTTP blind proxy)
    else:
        await websocket.close(code=4401, reason="Unauthorized")
        return

    state = await _get_service_state(service["service_id"])
    if state and not state.get("service_alive", False):
        await websocket.close(code=4503, reason="Service not ready — load the page first")
        return

    _audit(websocket, "websocket", ws_user, service["service_id"], 101)
    await proxy_websocket(websocket, service["upstream"], service["service_id"])


# ---------------------------------------------------------------------------
# HTTP catch-all
# ---------------------------------------------------------------------------

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"])
async def http_catch_all(request: Request, path: str) -> Response:
    host = request.headers.get("host", "").split(":")[0].lower()

    # ── Directory page ──────────────────────────────────────────────────────
    if DIRECTORY_HOST and host == DIRECTORY_HOST:
        return HTMLResponse(directory_page())

    # ── Generation service ──────────────────────────────────────────────────
    service = SERVICE_BY_HOST.get(host)
    if service is None:
        return HTMLResponse(not_found_page(host), status_code=404)

    # ── Auth check: user must be logged in to access services ──
    user = await _check_user_auth(request)
    kind = audit.is_page_or_action(
        request.method, request.url.path, request.headers.get("accept", "")
    )
    if user is None:
        from pages import login_page
        if kind is not None:
            _audit(request, "denied", None, service["service_id"], 401)
        return HTMLResponse(login_page(service.get("display_name", "servicio")), status_code=401)

    service_id = service["service_id"]
    state = await _get_service_state(service_id)

    # ocabra is unreachable — let it through and fail naturally
    if state is None:
        logger.warning("ocabra_unreachable service=%s, attempting blind proxy", service_id)
        try:
            return await proxy_http(request, service["upstream"], service_id, public_url=service["ui_url"])
        except Exception as exc:
            return HTMLResponse(
                f"<h1>Gateway error</h1><p>{exc}</p>",
                status_code=502,
            )

    # Service disabled
    if not state.get("enabled", True):
        return HTMLResponse(disabled_page(service["display_name"]), status_code=503)

    # Service alive → proxy transparently
    if state.get("service_alive", False):
        try:
            response = await proxy_http(
                request,
                service["upstream"],
                service_id,
                public_url=service["ui_url"],
            )
            if kind is not None:
                _audit(request, kind, user, service_id, response.status_code)
            return response
        except Exception as exc:
            logger.error("proxy_error service=%s error=%s", service_id, exc)
            if kind is not None:
                _audit(request, kind, user, service_id, 502)
            return HTMLResponse(f"<h1>Proxy error</h1><p>{exc}</p>", status_code=502)

    # ── Service is DOWN → trigger start, show loading page ─────────────────
    # Only trigger start for browser navigations (not background XHR/assets
    # from a stale tab still polling after the service went down).
    accept = request.headers.get("accept", "")
    is_browser_nav = "text/html" in accept

    if is_browser_nav:
        logger.info("service_down_starting service=%s", service_id)
        _audit(request, "service_start", user, service_id, 503)
        asyncio.create_task(_start_service_bg(service_id))
        return HTMLResponse(
            loading_page(service_id, service["display_name"], STARTUP_TIMEOUT_S),
            status_code=503,
            headers={"Retry-After": "5"},
        )

    # Non-browser requests while service is down → 503 + Retry-After
    return Response(
        content=f"Service {service_id!r} is not running",
        status_code=503,
        headers={"Retry-After": "10"},
        media_type="text/plain",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=GATEWAY_PORT, log_level="info")
