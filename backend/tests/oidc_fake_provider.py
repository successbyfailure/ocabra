"""A fake OIDC provider (Keycloak-like) for the tests: RSA keys, discovery,
JWKS and a token endpoint, all behind an ``httpx.MockTransport``."""

from __future__ import annotations

import json
import time
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
from cryptography.hazmat.primitives.asymmetric import rsa

ISSUER = "https://sso.test/realms/makers"
CLIENT_ID = "ocabra"


class FakeProvider:
    def __init__(self) -> None:
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.kid = "k1"
        # Claims the next login will carry (the test sets them).
        self.next_claims: dict = {}
        self.nonce: str | None = None
        self.token_calls: list[dict] = []

    # ── tokens ──
    def sign(self, claims: dict, *, kid: str | None = None, key=None) -> str:
        now = int(time.time())
        payload = {"iss": ISSUER, "iat": now, "exp": now + 300, **claims}
        return jwt.encode(
            payload, key or self.key, algorithm="RS256", headers={"kid": kid or self.kid}
        )

    def access_token(self, sub: str, *, aud="ocabra", azp="fulcrum", **extra) -> str:
        return self.sign({"sub": sub, "aud": aud, "azp": azp, "typ": "Bearer", **extra})

    # ── HTTP ──
    def jwks(self) -> dict:
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
        jwk.update({"kid": self.kid, "use": "sig", "alg": "RS256"})
        return {"keys": [jwk]}

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": ISSUER,
                    "authorization_endpoint": f"{ISSUER}/protocol/openid-connect/auth",
                    "token_endpoint": f"{ISSUER}/protocol/openid-connect/token",
                    "jwks_uri": f"{ISSUER}/protocol/openid-connect/certs",
                    "end_session_endpoint": f"{ISSUER}/protocol/openid-connect/logout",
                },
            )
        if path.endswith("/certs"):
            return httpx.Response(200, json=self.jwks())
        if path.endswith("/token"):
            form = {k: v[0] for k, v in parse_qs(request.content.decode()).items()}
            self.token_calls.append(form)
            if form.get("code") != "good-code" or not form.get("code_verifier"):
                return httpx.Response(400, json={"error": "invalid_grant"})
            claims = dict(self.next_claims)
            # Like Keycloak by default: client roles only in the access token.
            roles = claims.pop("resource_access", None)
            id_token = self.sign({"aud": CLIENT_ID, "nonce": self.nonce, **claims})
            access = self.sign(
                {"sub": claims["sub"], "aud": "account", "azp": CLIENT_ID}
                | ({"resource_access": roles} if roles else {})
            )
            return httpx.Response(
                200, json={"id_token": id_token, "access_token": access, "token_type": "Bearer"}
            )
        return httpx.Response(404)

    def client_factory(self):
        transport = httpx.MockTransport(self.handler)
        return lambda: httpx.AsyncClient(transport=transport)

    def remember_login(self, location: str) -> dict:
        """Parse the redirect to the provider and keep its nonce."""
        query = {k: v[0] for k, v in parse_qs(urlparse(location).query).items()}
        self.nonce = query.get("nonce")
        return query
