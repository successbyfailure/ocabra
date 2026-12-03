"""Forward one benchmark's inference without giving runners provider credentials."""

from __future__ import annotations

import asyncio
import json
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
from starlette.responses import JSONResponse, Response, StreamingResponse

from ocabra.benchmarks.capture import MAX_EXCHANGE_BYTES
from ocabra.benchmarks.providers import ProviderConnection

if TYPE_CHECKING:
    from ocabra.benchmarks.manager import BenchmarkManager

# Respuestas del proveedor que no dicen nada del modelo (límite de peticiones,
# pasarela caída): se reintentan aquí, porque los runners no lo hacen y las
# puntuaban como respuesta mala. Antes, kimi o minimax salían con un 0 % en
# Corrala que eran 429 del proveedor.
RETRY_STATUS = frozenset({429, 500, 502, 503, 504, 529})
# ~10 min en total. Con ~2 min (hasta 60 s), un 503 de Nvidia NIM que duró
# algo más tumbó dos suites de kimi (una tras 100 min midiendo, 02/12): los
# runners abortan con el primer error que les llega.
RETRY_DELAYS_S = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 180.0, 180.0)
MAX_RETRY_AFTER_S = 120.0


# Niveles de razonamiento que algunos modelos del proveedor no admiten, con el
# más cercano que sí. Mistral Large 4 en Nvidia NIM responde 400 «Invalid
# request» a ``reasoning_effort: "none"`` y acepta ``low``/``medium`` (02/12):
# sin esto, cada caso de Corrala que pide no razonar contaba como rechazo.
EFFORT_FALLBACK = {"none": "low", "minimal": "low"}


def retry_delay(attempt: int, retry_after: str | None) -> float:
    """Espera antes del reintento ``attempt`` (0, 1, …): la que pida el
    proveedor en ``Retry-After`` (segundos, con tope) o una progresiva."""
    try:
        wanted = float(retry_after) if retry_after is not None else None
    except ValueError:
        wanted = None
    if wanted is not None and wanted >= 0:
        return min(wanted, MAX_RETRY_AFTER_S)
    return RETRY_DELAYS_S[min(attempt, len(RETRY_DELAYS_S) - 1)]


@dataclass
class ProviderInference:
    provider: ProviderConnection
    model: str
    hub_url: str
    hub_key: str = field(repr=False)
    target: str
    attempt: tuple[uuid.UUID, uuid.UUID]
    allow_embeddings: bool = False
    token: str = field(default_factory=lambda: secrets.token_urlsafe(32), repr=False)
    client: httpx.AsyncClient = field(
        default_factory=lambda: httpx.AsyncClient(timeout=600, follow_redirects=False), repr=False
    )
    durations: list[int] = field(default_factory=list)
    successes: int = 0
    rejection: int | None = None
    errors: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    token_coverage: int = 0
    auxiliary: bool = False
    # Reintentos hechos por respuestas pasajeras del proveedor (no cuentan
    # como error si el reintento acaba bien).
    retries: int = 0
    max_retries: int = len(RETRY_DELAYS_S)
    # Niveles de razonamiento sustituidos porque el proveedor los rechaza
    # (``"none→low"`` → peticiones), y los que ya se sabe que rechaza.
    effort_downgrades: dict[str, int] = field(default_factory=dict)
    rejected_efforts: set[str] = field(default_factory=set)
    sleep: object = field(default=asyncio.sleep, repr=False)

    def usage(self) -> dict:
        return {
            "count": len(self.durations),
            "errors": self.errors,
            "retries": self.retries,
            "requestTimeMs": sum(self.durations),
            "inputTokens": self.input_tokens if self.token_coverage else None,
            "outputTokens": self.output_tokens if self.token_coverage else None,
            "tokenCoverage": self.token_coverage,
            **({"reasoningEffortDowngrades": dict(self.effort_downgrades)}
               if self.effort_downgrades else {}),
        }  # fmt: skip

    @staticmethod
    def _downgrade_effort(request: dict, effort: str) -> bytes:
        return json.dumps({**request, "reasoning_effort": EFFORT_FALLBACK[effort]}).encode()

    async def forward(self, endpoint: str, body: bytes, manager: BenchmarkManager) -> Response:
        try:
            request = json.loads(body)
        except ValueError:
            return JSONResponse({"error": {"message": "Solicitud JSON no válida"}}, status_code=400)
        if not isinstance(request, dict):
            return JSONResponse({"error": {"message": "Solicitud JSON no válida"}}, status_code=400)
        if endpoint == "embeddings" and self.allow_embeddings:
            self.auxiliary = True
            async with httpx.AsyncClient(timeout=600, follow_redirects=False) as client:
                try:
                    response = await client.post(
                        self.hub_url + "/v1/embeddings",
                        content=body,
                        headers={
                            "Authorization": f"Bearer {self.hub_key}",
                            "Content-Type": "application/json",
                        },
                    )
                except httpx.RequestError:
                    return JSONResponse(
                        {"error": {"message": "El servicio auxiliar no responde"}}, status_code=502
                    )
            return Response(
                response.content,
                response.status_code,
                media_type=response.headers.get("content-type"),
            )
        if endpoint != "chat/completions" or request.get("model") != self.model:
            return JSONResponse(
                {"error": {"message": "Esta prueba solo admite el modelo de chat elegido"}},
                status_code=400,
            )

        start = time.monotonic()
        attempt = 0
        effort = request.get("reasoning_effort")
        downgraded = False
        if isinstance(effort, str) and effort in self.rejected_efforts:
            body, downgraded = self._downgrade_effort(request, effort), True
        while True:
            try:
                upstream = await self.client.send(
                    self.client.build_request(
                        "POST",
                        self.provider.chat_url,
                        content=body,
                        headers={
                            "Authorization": f"Bearer {self.provider.api_key.get_secret_value()}",
                            "Content-Type": "application/json",
                        },
                    ),
                    stream=True,
                )
            except httpx.RequestError:
                if attempt < self.max_retries:
                    await self.sleep(retry_delay(attempt, None))
                    attempt += 1
                    self.retries += 1
                    continue
                self.errors += 1
                self.durations.append(round((time.monotonic() - start) * 1000))
                return JSONResponse(
                    {"error": {"message": "El proveedor de benchmark no responde"}},
                    status_code=502,
                )
            if (
                upstream.status_code == 400
                and not downgraded
                and isinstance(effort, str)
                and effort in EFFORT_FALLBACK
            ):
                # Puede que rechace el nivel de razonamiento: se prueba con el
                # más cercano que suele admitir. Si vuelve a dar 400, el
                # rechazo era por otra cosa y se trata como tal.
                await upstream.aclose()
                body, downgraded = self._downgrade_effort(request, effort), True
                continue
            if upstream.status_code in RETRY_STATUS and attempt < self.max_retries:
                retry_after = upstream.headers.get("retry-after")
                await upstream.aclose()
                await self.sleep(retry_delay(attempt, retry_after))
                attempt += 1
                self.retries += 1
                continue
            break
        content_type = upstream.headers.get("content-type", "application/json")
        status = upstream.status_code
        if downgraded and status < 400:
            self.rejected_efforts.add(str(effort))
            key = f"{effort}→{EFFORT_FALLBACK[str(effort)]}"
            self.effort_downgrades[key] = self.effort_downgrades.get(key, 0) + 1
        streamed = "event-stream" in content_type
        if status >= 400:
            self.errors += 1
            if status not in RETRY_STATUS:
                self.rejection = status
        if 300 <= status < 400:
            await upstream.aclose()
            self.errors += 1
            self.durations.append(round((time.monotonic() - start) * 1000))
            return JSONResponse(
                {"error": {"message": "El endpoint del proveedor devolvió una redirección"}},
                status_code=502,
            )

        async def relay():
            from ocabra.stats.collector import _extract_last_payload_from_stream

            captured = bytearray()
            truncated = False
            try:
                async for chunk in upstream.aiter_bytes():
                    free = max(0, MAX_EXCHANGE_BYTES - len(body) - len(captured))
                    captured.extend(chunk[:free])
                    truncated |= len(chunk) > free
                    yield chunk
                if 200 <= status < 300:
                    self.successes += 1
            except httpx.RequestError:
                self.errors += 1
            finally:
                duration = round((time.monotonic() - start) * 1000)
                self.durations.append(duration)
                try:
                    payload = (
                        _extract_last_payload_from_stream(captured, content_type)
                        if streamed
                        else json.loads(captured)
                    )
                except ValueError:
                    payload = None
                usage = payload.get("usage") if isinstance(payload, dict) else None
                if isinstance(usage, dict) and all(
                    isinstance(usage.get(key), int) and usage[key] >= 0
                    for key in ("prompt_tokens", "completion_tokens")
                ):
                    self.input_tokens += usage["prompt_tokens"]
                    self.output_tokens += usage["completion_tokens"]
                    self.token_coverage += 1
                manager.capture_exchange(
                    node=self.target,
                    attempt=self.attempt,
                    model=self.model,
                    path="/v1/chat/completions",
                    request=body[:MAX_EXCHANGE_BYTES],
                    response=bytes(captured),
                    status=status,
                    duration_ms=duration,
                    streamed=streamed,
                    truncated=truncated,
                )
                await upstream.aclose()

        headers = {
            name: upstream.headers[name] for name in ("retry-after",) if name in upstream.headers
        }
        if downgraded and status < 400:
            headers["X-Ocabra-Reasoning-Effort"] = EFFORT_FALLBACK[str(effort)]
        return StreamingResponse(
            relay(), status_code=status, media_type=content_type, headers=headers
        )
