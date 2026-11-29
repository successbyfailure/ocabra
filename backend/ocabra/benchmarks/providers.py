"""Resolve a configured inference provider for one benchmark attempt."""

from dataclasses import dataclass
from urllib.parse import urlsplit
from uuid import UUID

from cryptography.fernet import InvalidToken
from pydantic import SecretStr

from ocabra.config import settings
from ocabra.core.secrets_box import fernet
from ocabra.database import AsyncSessionLocal
from ocabra.db.benchmarks import BenchmarkProvider

ENVIRONMENT_PROVIDER_ID = UUID("00000000-0000-0000-0000-000000000001")


@dataclass(frozen=True)
class ProviderConnection:
    name: str
    chat_url: str
    api_key: SecretStr


def legacy_provider_available() -> bool:
    return bool(settings.benchmark_external_chat_url and settings.benchmark_external_api_key)


def chat_endpoint(configured_url: str) -> str:
    """Accept the complete endpoint or an OpenAI-compatible API base URL."""
    url = urlsplit(configured_url)
    path = url.path.rstrip("/") or "/v1"
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return url._replace(path=path).geturl()


async def provider_connection(provider_id: UUID | None) -> ProviderConnection:
    """Resolve the stored provider, or the environment default for older runs."""
    if provider_id is None or provider_id == ENVIRONMENT_PROVIDER_ID:
        url = settings.benchmark_external_chat_url
        key = settings.benchmark_external_api_key
        if url and key:
            return ProviderConnection("Proveedor del entorno", chat_endpoint(str(url)), key)
        raise LookupError("Selecciona un proveedor API configurado")
    async with AsyncSessionLocal() as session:
        provider = await session.get(BenchmarkProvider, provider_id)
    if provider is None:
        raise LookupError("El proveedor API de esta ejecución ya no existe")
    try:
        key = fernet().decrypt(provider.api_key_encrypted.encode()).decode()
    except InvalidToken as exc:
        raise ValueError("No se puede descifrar la clave del proveedor API") from exc
    return ProviderConnection(provider.name, chat_endpoint(provider.chat_url), SecretStr(key))


async def provider_models(connection: ProviderConnection) -> list[str]:
    """List IDs from the models endpoint adjacent to chat completions."""
    import httpx

    url = urlsplit(chat_endpoint(connection.chat_url))
    path = url.path
    models_url = url._replace(path=path.removesuffix("/chat/completions") + "/models").geturl()
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=False) as client:
            response = await client.get(
                models_url,
                headers={"Authorization": "Bearer " + connection.api_key.get_secret_value()},
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.HTTPStatusError as exc:
        raise ValueError(
            f"El catálogo del proveedor respondió HTTP {exc.response.status_code}"
        ) from exc
    except (httpx.RequestError, ValueError) as exc:
        raise ValueError("No se pudo leer el catálogo del proveedor") from exc
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("El proveedor no ha devuelto un catálogo de modelos compatible")
    ids = {
        row["id"]
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and 0 < len(row["id"]) <= 200
        and not row["id"].startswith("-")
        and all(ord(char) >= 32 for char in row["id"])
    }
    return sorted(ids, key=lambda name: (name.casefold(), name))
