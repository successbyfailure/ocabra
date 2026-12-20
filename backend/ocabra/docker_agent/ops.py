"""The Docker operations oCabra is allowed to perform, and nothing else.

Every Docker call of the api goes through :func:`run` or :func:`stream` by
operation name with typed arguments; the argv is built here, from validated
values. The docker agent (``python -m ocabra.docker_agent``, its own container,
the only one meant to hold ``/var/run/docker.sock``) exposes exactly these
operations over HTTP; the api uses this module directly only when no agent is
configured (see :mod:`ocabra.core.docker_ops`).

Why: with the socket, whoever controls the api could ``docker run -v /:/host``
and own the machine (SEG-03 in docs/REVISION-2026-11-16.md). Through the agent
the most they get is starting, stopping or updating oCabra's own services. Same
idea as hw-monitor, which alone may change GPU power limits and only accepts
``{gpu_index, limit_w}``.

Anything that would let a caller choose an image, a mount, a container outside
the catalogue or a shell command is rejected with :class:`OpError`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
from collections.abc import AsyncIterator, Awaitable, Callable
from types import SimpleNamespace
from typing import Any

from ocabra.config import settings

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_CONTAINER_ID = re.compile(r"^[0-9a-f]{12,64}$")
_MODEL_REF = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*){0,3}$")
_INSPECT_FIELDS = {"running": "{{.State.Running}}", "status": "{{.State.Status}}"}
_CONTAINER_ACTIONS = ("start", "stop", "restart")
_TRTLLM_PHASES = ("convert", "build")
_TRTLLM_BUILD_INTS = ("max_batch_size", "max_input_len", "max_seq_len")

#: Set by the agent's entry point. The api, running the same module locally,
#: is the api container itself; the agent has to find it.
AGENT_ENV = "OCABRA_DOCKER_AGENT"


class OpError(ValueError):
    """A request outside what an operation allows (answered as HTTP 400)."""


# ── helpers ──────────────────────────────────────────────────────────────────


def _result(code: int, stdout: str = "", stderr: str = "", **extra: Any) -> dict[str, Any]:
    return {"code": code, "stdout": stdout, "stderr": stderr, **extra}


async def _exec(argv: list[str], timeout: float | None = 120.0) -> dict[str, Any]:  # noqa: ASYNC109
    """Run ``argv``; exit 127 (never raises) without the docker CLI, 124 on timeout."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
        )
    except FileNotFoundError:
        return _result(127, "", "docker CLI not available")
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return _result(124, "", "timeout")
    return _result(
        proc.returncode or 0,
        out.decode("utf-8", errors="replace").strip(),
        err.decode("utf-8", errors="replace").strip(),
    )


def _str(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise OpError(f"'{key}' must be a non-empty string")
    return value


def _compose(*, services_profile: bool = False) -> list[str]:
    """``docker compose`` against oCabra's own project files, never caller-given ones."""
    project_dir = settings.compose_project_dir
    argv = ["docker", "compose"]
    # The real project name: inside the agent the files sit in /opt/ocabra, so
    # compose would call the project «ocabra» whatever the install folder is.
    # Another stack on the host named so got its containers recreated (an
    # isolated test stack's «install Ollama» replaced the hub's Ollama,
    # 2026-11-30), and an install in another folder got orphan containers.
    project = os.environ.get("OCABRA_COMPOSE_PROJECT", "").strip()
    if re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
        argv += ["-p", project]
    if services_profile:
        argv += ["--profile", "services"]
    argv += ["-f", f"{project_dir}/docker-compose.yml"]
    # A CPU-only install adds docker-compose.cpu.yml through COMPOSE_FILE in
    # .env (setup.sh --cpu): recreating Ollama without it would ask for a GPU
    # the host does not have. Only that known file, never an arbitrary one.
    compose_file = os.environ.get("COMPOSE_FILE", "")
    if "docker-compose.cpu.yml" in compose_file:
        argv += ["-f", f"{project_dir}/docker-compose.cpu.yml"]
    # An AMD install (setup.sh --amd) also has docker-compose.amd.yml: /dev/dri
    # for the api. Same rule: only that known file.
    if "docker-compose.amd.yml" in compose_file:
        argv += ["-f", f"{project_dir}/docker-compose.amd.yml"]
    # And /dev/kfd for the ROCm build when the host has it (docker-compose.rocm.yml).
    if "docker-compose.rocm.yml" in compose_file:
        argv += ["-f", f"{project_dir}/docker-compose.rocm.yml"]
    return argv + ["--env-file", f"{project_dir}/.env"]


def _catalogue() -> tuple[set[str], set[str]]:
    """Container names and compose services of the optional services catalogue."""
    from ocabra.core.service_manager import ServiceManager

    states = ServiceManager()._states.values()
    containers = {s.docker_container_name for s in states if s.docker_container_name}
    services = {s.compose_service_name for s in states if s.compose_service_name}
    return containers, services


def _catalogue_container(args: dict[str, Any]) -> str:
    name = _str(args, "container")
    if not _NAME.match(name) or name not in _catalogue()[0]:
        raise OpError(f"container '{name}' is not one of oCabra's services")
    return name


# ── optional services (ComfyUI, A1111, TRELLIS, ACE-Step, …) ─────────────────


async def _container_inspect(args: dict[str, Any]) -> dict[str, Any]:
    container = _catalogue_container(args)
    field = args.get("field")
    if field not in _INSPECT_FIELDS:
        raise OpError(f"'field' must be one of {sorted(_INSPECT_FIELDS)}")
    return await _exec(["docker", "inspect", "-f", _INSPECT_FIELDS[field], container])


async def _container_stats(args: dict[str, Any]) -> dict[str, Any]:
    container = _catalogue_container(args)
    return await _exec(["docker", "stats", "--no-stream", "--format", "{{json .}}", container])


async def _container_action(args: dict[str, Any]) -> dict[str, Any]:
    container = _catalogue_container(args)
    action = args.get("action")
    if action not in _CONTAINER_ACTIONS:
        raise OpError(f"'action' must be one of {list(_CONTAINER_ACTIONS)}")
    return await _exec(["docker", action, container])


async def _compose_up_service(args: dict[str, Any]) -> dict[str, Any]:
    service = _str(args, "service")
    if service not in _catalogue()[1]:
        raise OpError(f"service '{service}' is not one of oCabra's services")
    argv = _compose(services_profile=True) + [
        "up", "-d", "--build", "--pull", "missing", service,
    ]  # fmt: skip
    return await _exec(argv, timeout=None)  # first build of a service can take long


# ── the shared Ollama daemon ─────────────────────────────────────────────────


async def _ollama_ps(_args: dict[str, Any]) -> dict[str, Any]:
    return await _exec(_compose() + ["ps", "-q", "ollama"])


async def _ollama_env(_args: dict[str, Any]) -> dict[str, Any]:
    """``.Config.Env`` of the running ollama container (what it was started with)."""
    ps = await _ollama_ps({})
    container = ps["stdout"].splitlines()[0].strip() if ps["code"] == 0 and ps["stdout"] else ""
    if not _CONTAINER_ID.match(container):
        return _result(1, "", "ollama container not running")
    return await _exec(["docker", "inspect", "-f", "{{json .Config.Env}}", container])


async def _ollama_uses_build(_args: dict[str, Any]) -> dict[str, Any]:
    """Whether the ollama service is built (``build:``) rather than pulled.

    Answers only the boolean: the api used to read ``compose config`` itself,
    which is the whole resolved configuration with every service's secrets.
    """
    config = await _exec(_compose() + ["config", "--format=json"])
    uses_build = False
    if config["code"] == 0 and config["stdout"]:
        try:
            svc = (json.loads(config["stdout"]).get("services") or {}).get("ollama") or {}
            uses_build = "build" in svc
        except ValueError:
            uses_build = False
    return _result(config["code"], "", config["stderr"], uses_build=uses_build)


async def _ollama_pull(_args: dict[str, Any]) -> dict[str, Any]:
    return await _exec(_compose() + ["pull", "ollama"], timeout=None)


async def _ollama_build_pull(_args: dict[str, Any]) -> dict[str, Any]:
    return await _exec(_compose() + ["build", "--pull", "ollama"], timeout=None)


async def _ollama_recreate(_args: dict[str, Any]) -> dict[str, Any]:
    argv = _compose() + ["up", "-d", "--no-deps", "--force-recreate", "ollama"]
    return await _exec(argv, timeout=600)


# ── self-update ──────────────────────────────────────────────────────────────


async def _own_project() -> str | None:
    """The compose project of the container running this code (None outside compose)."""
    own = await _exec(["docker", "inspect", socket.gethostname()])
    try:
        labels = (json.loads(own["stdout"])[0].get("Config") or {}).get("Labels") or {}
    except (ValueError, IndexError):
        return None
    project = labels.get("com.docker.compose.project")
    return project if isinstance(project, str) and _NAME.match(project) else None


async def _api_container() -> str | None:
    """The api container: this one, or (from the agent) its compose sibling."""
    if os.environ.get(AGENT_ENV) != "1":
        return socket.gethostname()
    project = await _own_project()
    if not project:
        return None
    found = await _exec(
        [
            "docker", "ps", "-q",
            "--filter", f"label=com.docker.compose.project={project}",
            "--filter", "label=com.docker.compose.service=api",
            # Solo el contenedor que creó compose: la imagen del api también
            # lleva las etiquetas de proyecto y servicio, así que un
            # ``docker run`` con ella (06/12: contenedores de autodestilación)
            # se colaba como «el api» y los entrenamientos fallaban con
            # «the api has no mount at /data/training». ``oneoff`` solo lo pone
            # compose en el contenedor.
            "--filter", "label=com.docker.compose.oneoff=False",
        ]
    )  # fmt: skip
    first = found["stdout"].splitlines()[0].strip() if found["stdout"] else ""
    return first if _CONTAINER_ID.match(first) else None


async def _deployment():
    from ocabra.core.self_update import Deployment, deployment_from_inspect

    container = await _api_container()
    if not container:
        return Deployment("manual", "No se encontró el contenedor de la API.")
    inspected = await _exec(["docker", "inspect", container])
    if inspected["code"] != 0:
        return Deployment(
            "manual", f"No se pudo inspeccionar el contenedor: {inspected['stderr'][:200]}"
        )
    try:
        info = json.loads(inspected["stdout"])[0]
    except (ValueError, IndexError):
        return Deployment("manual", "Respuesta inesperada de docker inspect.")
    return deployment_from_inspect(info, container)


async def _self_deployment(_args: dict[str, Any]) -> dict[str, Any]:
    from dataclasses import asdict

    return _result(0, deployment=asdict(await _deployment()))


async def _updater_status(_args: dict[str, Any]) -> dict[str, Any]:
    from ocabra.core.self_update import UPDATER_NAME

    inspected = await _exec(
        ["docker", "inspect", "--format", "{{json .State}}", UPDATER_NAME], timeout=10
    )
    if inspected["code"] != 0:
        return _result(0, status=None)
    try:
        state = json.loads(inspected["stdout"])
    except ValueError:
        return _result(0, status=None)
    logs = await _exec(["docker", "logs", "--tail", "40", UPDATER_NAME], timeout=10)
    text = logs["stdout"] + (("\n" + logs["stderr"]) if logs["stderr"].strip() else "")
    return _result(
        0,
        status={
            "running": state.get("Running"),
            "exit_code": state.get("ExitCode"),
            "finished_at": state.get("FinishedAt"),
            "log": text.splitlines()[-40:],
        },
    )


async def _updater_remove(_args: dict[str, Any]) -> dict[str, Any]:
    from ocabra.core.self_update import UPDATER_NAME

    return await _exec(["docker", "rm", "-f", UPDATER_NAME], timeout=20)


async def _updater_launch(args: dict[str, Any]) -> dict[str, Any]:
    """Start the updater for a published ``X.Y.Z`` release of this same deployment.

    The caller picks the version only; the image, mounts and script are built
    here from the api container's own compose labels.
    """
    from ocabra.core.self_update import parse_version, updater_launch_argv

    target, current = _str(args, "version"), _str(args, "current")
    if not parse_version(target) or not parse_version(current) or target.startswith("v"):
        raise OpError("'version' and 'current' must be X.Y.Z")
    dep = await _deployment()
    if not dep.can_apply:
        raise OpError(dep.reason or "this deployment does not update itself")
    return await _exec(updater_launch_argv(dep, target, current), timeout=60)


# ── TensorRT-LLM engine compilation ──────────────────────────────────────────


def _trtllm_job(args: dict[str, Any]) -> SimpleNamespace:
    from ocabra.core.trtllm_compile_manager import TrtllmCompileManager

    engine = _str(args, "engine_name")
    if not _NAME.match(engine):
        raise OpError("'engine_name' may only contain letters, digits, '.', '_' and '-'")
    model = _str(args, "source_model")
    if not _MODEL_REF.match(model) or ".." in model:
        raise OpError("'source_model' is not a model reference")
    dtype = args.get("dtype")
    if dtype not in TrtllmCompileManager._DTYPE_MAP:
        raise OpError(f"'dtype' must be one of {sorted(TrtllmCompileManager._DTYPE_MAP)}")
    gpus = args.get("gpu_indices")
    if (
        not isinstance(gpus, list)
        or not gpus
        or not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64 for g in gpus)
    ):
        raise OpError("'gpu_indices' must be a non-empty list of GPU indices")
    raw_config = args.get("config") or {}
    if not isinstance(raw_config, dict):
        raise OpError("'config' must be an object")
    config: dict[str, int] = {}
    for key in _TRTLLM_BUILD_INTS:
        if key in raw_config:
            value = raw_config[key]
            if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= 1 << 20:
                raise OpError(f"config.{key} must be a positive integer")
            config[key] = value
    return SimpleNamespace(
        engine_name=engine, source_model=model, dtype=dtype, gpu_indices=gpus, config=config
    )


#: Label of the jobs (training, wake words) an agent runs attached; its value is
#: the agent's compose project. See :func:`remove_orphan_jobs`.
JOB_LABEL = "ocabra.attached-job"


async def remove_orphan_jobs() -> list[str]:
    """Remove the job containers a previous agent left running.

    A job container lives only while the agent streams it: when the agent
    stops (a deploy recreates it), its attached ``docker run`` dies but the
    container carries on, nobody reads it, and the api has already marked the
    job failed (07/12: a wake-word preparation kept cloning voices with the
    api for 20 minutes after a deploy; a LoRA would keep its GPU). Called at
    the agent's startup, before it runs anything. Only containers with this
    agent's compose project in :data:`JOB_LABEL`, never another stack's.
    """
    project = await _own_project()
    if not project:
        return []
    found = await _exec(["docker", "ps", "-aq", "--filter", f"label={JOB_LABEL}={project}"])
    ids = [i for i in found["stdout"].split() if _CONTAINER_ID.match(i)]
    if ids:
        await _exec(["docker", "rm", "-f", *ids], timeout=60)
    return ids


async def _job_label() -> list[str]:
    """``--label`` for a job container, so a restarted agent can clean it up."""
    project = await _own_project() if os.environ.get(AGENT_ENV) == "1" else None
    return ["--label", f"{JOB_LABEL}={project}"] if project else []


async def _attached_container(
    argv: list[str], name: str, *, env: dict[str, str] | None = None
) -> AsyncIterator[str]:
    """Run ``docker run`` attached under ``--name name``, yielding its output.

    The last item is ``EXIT_MARKER<code>``. When the consumer stops early (the
    api cancels, unloads, or the client goes away), the container is stopped:
    SIGTERM to the attached ``docker run`` (proxied to the container), then
    ``docker rm -f`` by name. Killing only the CLI with SIGKILL, as before,
    left the container running (a compile carried on; a server kept its port).
    """
    assert argv[1:3] == ["run", "--rm"], argv
    argv = [*argv[:3], "--name", name, *argv[3:]]
    await _exec(["docker", "rm", "-f", name], timeout=30)  # a leftover from a crash
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        # Secrets go by environment (``-e NAME`` without a value in argv), never
        # in the command line, which ``ps`` and ``docker inspect`` show.
        env={**os.environ, **env} if env else None,
    )
    assert proc.stdout is not None
    try:
        async for raw in proc.stdout:
            yield raw.decode("utf-8", errors="replace").rstrip()
        yield f"{EXIT_MARKER}{await proc.wait()}"
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=20)
            except TimeoutError:
                proc.kill()
                await proc.wait()
            await _exec(["docker", "rm", "-f", name], timeout=30)


async def _trtllm_phase(args: dict[str, Any]) -> AsyncIterator[str]:
    """Run one compile phase, yielding its output lines; the last is ``\x00exit:<code>``."""
    from ocabra.core.trtllm_compile_manager import build_trtllm_docker_cmd

    phase = args.get("phase")
    if phase not in _TRTLLM_PHASES:
        raise OpError(f"'phase' must be one of {list(_TRTLLM_PHASES)}")
    job = _trtllm_job(args)
    argv = build_trtllm_docker_cmd(job, phase)
    async for line in _attached_container(argv, f"ocabra-trtllm-{phase}-{job.engine_name}"):
        yield line


_TRTLLM_SERVE_BACKENDS = ("trt", "pytorch")
_TRTLLM_SERVE_INTS = ("max_batch_size", "max_num_tokens", "max_seq_len")


def _under(path: str, root: str, what: str) -> str:
    """``path`` if it is inside ``root`` (no ``..``), else :class:`OpError`."""
    clean = os.path.normpath(path)
    root = os.path.normpath(root)
    if ".." in path.split("/") or not (clean == root or clean.startswith(root + "/")):
        raise OpError(f"'{what}' must be inside {root}")
    return clean


def _to_host(path: str) -> str:
    container = os.path.normpath(settings.tensorrt_llm_docker_models_mount_container)
    host = os.path.normpath(settings.tensorrt_llm_docker_models_mount_host)
    return host + path[len(container) :]


async def _trtllm_serve(args: dict[str, Any]) -> AsyncIterator[str]:
    """Serve a compiled engine with ``trtllm-serve`` in the TensorRT-LLM image.

    The container shares the api's network namespace (so the api reaches it on
    ``127.0.0.1:<port>`` as with the other launch modes); the agent finds the
    api container itself. Image and mounts come from the settings; the engine
    and tokenizer must be inside the models mount, the port inside the worker
    range. GPUs are the ones the scheduler assigned (``--gpus all`` before:
    the assignment never reached the container).
    """
    models = settings.tensorrt_llm_docker_models_mount_container
    engine = _under(_str(args, "engine_dir"), f"{models}/tensorrt_llm", "engine_dir")
    tokenizer = args.get("tokenizer_path")
    if tokenizer is not None:
        tokenizer = _under(_str(args, "tokenizer_path"), models, "tokenizer_path")
    port = args.get("port")
    if not (
        isinstance(port, int)
        and not isinstance(port, bool)
        and settings.worker_port_range_start <= port < settings.worker_port_range_end
    ):
        raise OpError("'port' must be inside the worker port range")
    backend = args.get("backend", "trt")
    if backend not in _TRTLLM_SERVE_BACKENDS:
        raise OpError(f"'backend' must be one of {list(_TRTLLM_SERVE_BACKENDS)}")
    gpus = args.get("gpu_indices")
    if (
        not isinstance(gpus, list)
        or not gpus
        or not all(isinstance(g, int) and not isinstance(g, bool) and 0 <= g < 64 for g in gpus)
    ):
        raise OpError("'gpu_indices' must be a non-empty list of GPU indices")
    trust = args.get("trust_remote_code", False)
    if not isinstance(trust, bool):
        raise OpError("'trust_remote_code' must be a boolean")
    serve = ["serve", _to_host(engine), "--host", "127.0.0.1", "--port", str(port)]
    serve += ["--backend", backend]
    if tokenizer:
        serve += ["--tokenizer", _to_host(tokenizer)]
    for key in _TRTLLM_SERVE_INTS:
        value = args.get(key)
        if value is None:
            continue
        if not isinstance(value, int) or isinstance(value, bool) or not 0 < value <= 1 << 22:
            raise OpError(f"'{key}' must be a positive integer")
        serve += [f"--{key}", str(value)]
    if trust:
        serve.append("--trust_remote_code")
    api = await _api_container()
    if not api:
        raise OpError("api container not found")
    host_models = settings.tensorrt_llm_docker_models_mount_host
    argv = [
        "docker", "run", "--rm",
        "--gpus", f"device={','.join(str(g) for g in gpus)}",
        "--ipc=host",
        f"--network=container:{api}",
        "-v", f"{host_models}:{host_models}",
    ]  # fmt: skip
    hf_host = settings.tensorrt_llm_docker_hf_cache_mount_host
    if hf_host:
        argv += ["-v", f"{hf_host}:{hf_host}"]
    argv += [settings.tensorrt_llm_docker_image, "trtllm-serve", *serve]
    async for line in _attached_container(argv, f"ocabra-trtllm-serve-{port}"):
        yield line


async def _trtllm_pull_image(_args: dict[str, Any]) -> dict[str, Any]:
    """Pull the TensorRT-LLM image of the settings (installing the backend).

    No arguments: the caller cannot choose what to pull. Tens of GB, so no
    timeout. Returns the image's digest.
    """
    image = settings.tensorrt_llm_docker_image
    pulled = await _exec(["docker", "pull", image], timeout=None)
    if pulled["code"] != 0:
        return pulled
    digest = await _exec(
        ["docker", "image", "inspect", "--format", "{{index .RepoDigests 0}}", image]
    )
    return _result(0, pulled["stdout"][-2000:], "", image=image, digest=digest["stdout"] or image)


async def _host_helper(entrypoint: str, *args: str) -> dict[str, Any]:
    """A throwaway container in the host's PID namespace, with a fixed command."""
    image = str(settings.tensorrt_llm_host_helper_image).strip() or "ocabra-api:slim"
    return await _exec(
        ["docker", "run", "--rm", "--pid=host", "--entrypoint", entrypoint, image, *args],
        timeout=60,
    )


async def _trtllm_orphan_groups() -> tuple[dict[str, Any], set[int]]:
    from ocabra.backends.tensorrt_llm_backend import TensorRTLLMBackend

    ps = await _host_helper("ps", "-eo", "pid=,pgid=,args=")
    groups: set[int] = set()
    for line in ps["stdout"].splitlines() if ps["code"] == 0 else ():
        parsed = TensorRTLLMBackend._parse_host_ps_line(line)
        if parsed and parsed[1] > 1 and TensorRTLLMBackend._is_orphaned_trt_command(parsed[2]):
            groups.add(parsed[1])
    return ps, groups


async def _trtllm_host_orphans(_args: dict[str, Any]) -> dict[str, Any]:
    ps, groups = await _trtllm_orphan_groups()
    return _result(ps["code"], "", ps["stderr"], pgids=sorted(groups))


async def _trtllm_kill_orphans(args: dict[str, Any]) -> dict[str, Any]:
    """Kill orphaned TRT-LLM process groups on the host.

    Only groups that are orphaned ``trtllm-serve`` runs right now (same rule as
    the backend) are killed, whatever ``pgids`` asks for: a caller cannot use
    this to kill an arbitrary host process.
    """
    raw = args.get("pgids")
    if not isinstance(raw, list) or not all(isinstance(p, int) and p > 1 for p in raw):
        raise OpError("'pgids' must be a list of process group ids")
    _ps, orphans = await _trtllm_orphan_groups()
    targets = sorted(set(raw) & orphans)
    if not targets:
        return _result(0, killed=[])
    groups = " ".join(f"-{pgid}" for pgid in targets)
    script = f"kill -TERM -- {groups} 2>/dev/null || true; sleep 2; kill -KILL -- {groups} 2>/dev/null || true"
    killed = await _host_helper("sh", "-lc", script)
    return _result(killed["code"], "", killed["stderr"], killed=targets)


EXIT_MARKER = "\x00exit:"

# ── Training (LoRA/QLoRA with Unsloth) ───────────────────────────────────────

_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_TRAINING_KINDS = {
    # kind: (subfolder, script and arguments inside the container, needs a GPU)
    "job": ("jobs", ["/work/train.py", "--job", "/work/job.json"], True),
    "validate": ("jobs", ["/work/train.py", "--job", "/work/job.json", "--validate"], False),
    "dataset": ("datasets", ["/work/build_mix.py", "--recipe", "/work/recipe.json",
                             "--out", "/work/out"], False),
}  # fmt: skip

# Palabras de activación (microWakeWord): otra imagen, la carpeta del trabajo
# bajo ``wakeword/jobs`` y la caché de recursos propia.
_WAKEWORD_SCRIPT = ["/work/wakeword_train.py", "--job", "/work/job.json"]
_WAKEWORD_KINDS = {
    # kind: (script and arguments inside the container, needs a GPU)
    # Sin GPU y en la red del api: voces clonadas y filtro STT por la API de
    # oCabra (127.0.0.1:8000) con la clave temporal del dueño del trabajo.
    "wakeword-prepare": ([*_WAKEWORD_SCRIPT, "--stop-after", "generating"], False),
    "wakeword-train": (_WAKEWORD_SCRIPT, True),
}  # fmt: skip
_API_KEY = re.compile(r"^[A-Za-z0-9_-]{16,256}$")


async def _api_mount_source(destination: str) -> str:
    """Host path of the api's mount at ``destination`` (``/data/training``).

    The training container runs beside the api, not inside it: it needs the
    host path of the folder the api wrote, which only the api's own mounts know.
    """
    api = await _api_container()
    if not api:
        raise OpError("api container not found")
    found = await _exec(["docker", "inspect", api])
    try:
        mounts = json.loads(found["stdout"])[0].get("Mounts") or []
    except (ValueError, IndexError) as exc:
        raise OpError("cannot inspect the api container") from exc
    source = _mount_source(mounts, destination)
    if source is None:
        raise OpError(f"the api has no mount at {destination}")
    return source


def _mount_source(mounts: list[dict[str, Any]], destination: str) -> str | None:
    wanted = os.path.normpath(destination)
    for mount in mounts:
        source = mount.get("Source") or ""
        if os.path.normpath(mount.get("Destination") or "") == wanted and source.startswith("/"):
            return source
    return None


def _training_argv(kind: str, ident: str, gpu: int | None, host_root: str) -> list[str]:
    folder, script, needs_gpu = _TRAINING_KINDS[kind]
    uid = os.environ.get("OCABRA_UID", "1000")
    gid = os.environ.get("OCABRA_GID", "1000")
    argv = [
        "docker", "run", "--rm", "--ipc=host",
        "-u", f"{uid}:{gid}",
        "-w", "/work",
        "-e", "HOME=/work/.home",
        "-e", "HF_HOME=/cache/hf",
        "-e", "TRITON_CACHE_DIR=/work/.home/.triton",
        "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "-e", "PYTHONUNBUFFERED=1",
        # tqdm rewrites one line with \r and never ends it: past 64 KB the
        # agent's line reader fails. Progress comes as @@ events instead.
        "-e", "TQDM_DISABLE=1",
        "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1",
        "-e", "HF_DATASETS_DISABLE_PROGRESS_BARS=1",
        "-v", f"{host_root}/{folder}/{ident}:/work",
        "-v", f"{host_root}/cache:/cache",
    ]  # fmt: skip
    if settings.hf_token:
        argv += ["-e", "HF_TOKEN"]
    if needs_gpu:
        argv += ["--gpus", f"device={gpu}"]
    else:
        argv += ["-e", "CUDA_VISIBLE_DEVICES="]
    return [*argv, "--entrypoint", "python3", settings.training_image, "-u", *script]


async def _training_run(args: dict[str, Any]) -> AsyncIterator[str]:
    """Run a training job or a dataset build in the Unsloth image.

    Only the job's (or dataset's) own folder under the api's training mount and
    the shared download cache are mounted; the image comes from the settings
    and the script is fixed by ``kind``. A job gets exactly the GPU the api
    reserved for it; a dataset build gets none.
    """
    kind = args.get("kind")
    if kind not in _TRAINING_KINDS and kind not in _WAKEWORD_KINDS:
        raise OpError(f"'kind' must be one of {sorted([*_TRAINING_KINDS, *_WAKEWORD_KINDS])}")
    ident = _str(args, "id")
    if not _UUID.match(ident):
        raise OpError("'id' must be a UUID")
    if kind in _WAKEWORD_KINDS:
        async for line in _wakeword_run(kind, ident, args):
            yield line
        return
    gpu = args.get("gpu")
    if _TRAINING_KINDS[kind][2]:
        if not isinstance(gpu, int) or isinstance(gpu, bool) or not 0 <= gpu < 64:
            raise OpError("'gpu' must be a GPU index")
    else:
        gpu = None
    host_root = await _api_mount_source(settings.training_data_dir)
    argv = _training_argv(kind, ident, gpu, host_root)
    argv = [*argv[:3], *await _job_label(), *argv[3:]]
    env_token = {"HF_TOKEN": settings.hf_token} if settings.hf_token else {}
    async for line in _attached_container(
        argv, f"ocabra-training-{kind}-{ident[:8]}", env=env_token
    ):
        yield line


def _wakeword_argv(
    kind: str, ident: str, gpu: int | None, host_root: str, api: str | None
) -> list[str]:
    """``docker run`` del entrenador de palabras de activación.

    Monta solo la carpeta del trabajo (``/work``) y la caché de recursos
    (``/cache/wakeword``). ``wakeword-prepare`` va sin GPU y en la red del api
    (``--network=container:<api>``) para hablar con ``127.0.0.1:8000``; la
    clave (temporal, del dueño del trabajo) va por entorno (``-e OCABRA_API_KEY`` sin valor), nunca
    en la línea de órdenes. ``wakeword-train`` recibe exactamente la GPU
    reservada y el tope de memoria de TensorFlow.
    """
    script, needs_gpu = _WAKEWORD_KINDS[kind]
    uid = os.environ.get("OCABRA_UID", "1000")
    gid = os.environ.get("OCABRA_GID", "1000")
    cache = settings.wakeword_cache_host_dir.strip() or f"{host_root}/cache/wakeword"
    argv = [
        "docker", "run", "--rm", "--shm-size=8g",
        "-u", f"{uid}:{gid}",
        "-w", "/work",
        "-e", "HOME=/work/.home",
        "-e", "HF_HOME=/cache/wakeword/hf",
        "-e", "WAKEWORD_CACHE=/cache/wakeword",
        "-e", "CUDA_DEVICE_ORDER=PCI_BUS_ID",
        "-e", "PYTHONUNBUFFERED=1",
        "-e", "TQDM_DISABLE=1",
        "-e", "HF_HUB_DISABLE_PROGRESS_BARS=1",
        "-e", "HF_DATASETS_DISABLE_PROGRESS_BARS=1",
        "-v", f"{host_root}/wakeword/jobs/{ident}:/work",
        "-v", f"{cache}:/cache/wakeword",
    ]  # fmt: skip
    if settings.hf_token:
        argv += ["-e", "HF_TOKEN"]
    if needs_gpu:
        argv += [
            "--gpus", f"device={gpu}",
            "-e", f"WAKEWORD_TF_MEMORY_MB={int(settings.wakeword_tf_memory_mb)}",
        ]  # fmt: skip
    else:
        argv += [
            "-e", "CUDA_VISIBLE_DEVICES=",
            f"--network=container:{api}",
            "-e", "OCABRA_API_URL=http://127.0.0.1:8000",
            "-e", "OCABRA_API_KEY",
        ]  # fmt: skip
    return [*argv, "--entrypoint", "python3", settings.wakeword_training_image, "-u", *script]


async def _wakeword_run(kind: str, ident: str, args: dict[str, Any]) -> AsyncIterator[str]:
    """Las dos ejecuciones de un trabajo de palabra de activación (ver :func:`_wakeword_argv`)."""
    env: dict[str, str] = {"HF_TOKEN": settings.hf_token} if settings.hf_token else {}
    gpu = None
    api = None
    if _WAKEWORD_KINDS[kind][1]:
        gpu = args.get("gpu")
        if not isinstance(gpu, int) or isinstance(gpu, bool) or not 0 <= gpu < 64:
            raise OpError("'gpu' must be a GPU index")
    else:
        key = args.get("api_key")
        if not isinstance(key, str) or not _API_KEY.match(key):
            raise OpError("'api_key' must be a non-empty API key")
        env["OCABRA_API_KEY"] = key
        api = await _api_container()
        if not api:
            raise OpError("api container not found")
    host_root = await _api_mount_source(settings.training_data_dir)
    argv = _wakeword_argv(kind, ident, gpu, host_root, api)
    argv = [*argv[:3], *await _job_label(), *argv[3:]]
    async for line in _attached_container(argv, f"ocabra-{kind}-{ident[:8]}", env=env):
        yield line


OPERATIONS: dict[str, Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]] = {
    "container.inspect": _container_inspect,
    "container.stats": _container_stats,
    "container.action": _container_action,
    "compose.up_service": _compose_up_service,
    "ollama.ps": _ollama_ps,
    "ollama.env": _ollama_env,
    "ollama.uses_build": _ollama_uses_build,
    "ollama.pull": _ollama_pull,
    "ollama.build_pull": _ollama_build_pull,
    "ollama.recreate": _ollama_recreate,
    "self.deployment": _self_deployment,
    "updater.status": _updater_status,
    "updater.remove": _updater_remove,
    "updater.launch": _updater_launch,
    "trtllm.host_orphans": _trtllm_host_orphans,
    "trtllm.kill_orphans": _trtllm_kill_orphans,
    "trtllm.pull_image": _trtllm_pull_image,
}

STREAM_OPERATIONS: dict[str, Callable[[dict[str, Any]], AsyncIterator[str]]] = {
    "training.run": _training_run,
    "trtllm.phase": _trtllm_phase,
    "trtllm.serve": _trtllm_serve,
}


async def run(op: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run operation ``op``; raises :class:`OpError` for anything not allowed."""
    handler = OPERATIONS.get(op)
    if handler is None:
        raise OpError(f"unknown operation '{op}'")
    return await handler(dict(args or {}))


def stream(op: str, args: dict[str, Any] | None = None) -> AsyncIterator[str]:
    """Start streaming operation ``op`` (validation errors raise on first iteration)."""
    handler = STREAM_OPERATIONS.get(op)
    if handler is None:
        raise OpError(f"unknown operation '{op}'")
    return handler(dict(args or {}))
