import asyncio
from logging.config import fileConfig

from sqlalchemy.ext.asyncio import create_async_engine

import ocabra.db.access_log  # noqa: F401  (AccessLogEntry)

# Import all models so Alembic can detect them. Without auth (users, groups)
# the metadata had foreign keys to tables it didn't know and
# `alembic check` / autogenerate died with NoReferencedTableError (INF-12).
import ocabra.db.agents  # noqa: F401  (Agent + AgentMCPServer)
import ocabra.db.auth  # noqa: F401  (User, Group, ApiKey, ...)
import ocabra.db.benchmarks  # noqa: F401
import ocabra.db.cloud  # noqa: F401
import ocabra.db.federation  # noqa: F401
import ocabra.db.gpu_power_settings  # noqa: F401  (GpuPowerSetting)
import ocabra.db.mcp  # noqa: F401  (MCPServer)
import ocabra.db.media_jobs  # noqa: F401  (MediaJob)
import ocabra.db.model_config  # noqa: F401  (includes ModelConfig + ModelProfile)
import ocabra.db.openai_batches  # noqa: F401  (OpenAIFile + OpenAIBatch)
import ocabra.db.server_config  # noqa: F401
import ocabra.db.stats  # noqa: F401  (RequestStat, ToolCallStat, ...)
import ocabra.db.training  # noqa: F401  (TrainingDataset, TrainingJob)
import ocabra.db.trtllm  # noqa: F401
import ocabra.db.videos  # noqa: F401  (VideoJob)
import ocabra.db.wakeword  # noqa: F401  (WakewordSampleSet, WakewordJob)
from alembic import context
from ocabra.config import settings
from ocabra.database import Base

config = context.config
config.set_main_option("sqlalchemy.url", settings.database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection):
    context.configure(connection=connection, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    engine = create_async_engine(settings.database_url)
    async with engine.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await engine.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
