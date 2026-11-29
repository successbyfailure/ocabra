"""Resolve a configured inference provider for one benchmark attempt."""

from dataclasses import dataclass
from uuid import UUID

from cryptography.fernet import InvalidToken
from pydantic import SecretStr

from ocabra.config import settings
from ocabra.core.secrets_box import fernet
from ocabra.database import AsyncSessionLocal
from ocabra.db.benchmarks import BenchmarkProvider


@dataclass(frozen=True)
class ProviderConnection:
    name: str
    chat_url: str
    api_key: SecretStr


def legacy_provider_available() -> bool:
    return bool(settings.benchmark_external_chat_url and settings.benchmark_external_api_key)


async def provider_connection(provider_id: UUID | None) -> ProviderConnection:
    """Resolve the stored provider, or the environment default for older runs."""
    if provider_id is None:
        url = settings.benchmark_external_chat_url
        key = settings.benchmark_external_api_key
        if url and key:
            return ProviderConnection("Proveedor del entorno", str(url), key)
        raise LookupError("Selecciona un proveedor API configurado")
    async with AsyncSessionLocal() as session:
        provider = await session.get(BenchmarkProvider, provider_id)
    if provider is None:
        raise LookupError("El proveedor API de esta ejecución ya no existe")
    try:
        key = fernet().decrypt(provider.api_key_encrypted.encode()).decode()
    except InvalidToken as exc:
        raise ValueError("No se puede descifrar la clave del proveedor API") from exc
    return ProviderConnection(provider.name, provider.chat_url, SecretStr(key))
