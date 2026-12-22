"""Resumable downloads of Hugging Face repo files.

``huggingface_hub`` (2.x) writes every download to a temporary file with a
random name and deletes it when the download fails. A cut connection therefore
always started over, and a process killed mid-download (an api restart) left
that temporary file behind for good: it could never be reused and it counted
as used space, so the free-space check then refused the retry (tester report,
2026-12-21).

Here each file is downloaded to a partial file with a stable name,
``.<name>.<etag>.incomplete`` next to its destination, continued with an HTTP
``Range`` request on the next attempt — whether that is a retry after a network
error, a relaunch of the job or the automatic resume after a restart — and
renamed into place once complete. Files of ``_PARALLEL_MIN_BYTES`` or more
are fetched in ``_CHUNK_BYTES`` chunks over ``_CONNECTIONS`` parallel
connections: one connection to the Hub's CDN tops out around 110–140 MB/s,
eight reach ~315 MB/s, as fast as ``hf_xet`` (measured on the hub, 2026-12-22).
How far each chunk got is kept next to the partial file
(``.<name>.<etag>.parts.incomplete``), so a resume continues every chunk where
it stopped. The local metadata ``huggingface_hub`` keeps
(``.cache/huggingface/download``) is written the same way it would, so its own
change check (updates) keeps working on folders filled from here.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx
import structlog
from huggingface_hub import get_hf_file_metadata, hf_hub_url
from huggingface_hub._local_folder import read_download_metadata, write_download_metadata
from huggingface_hub.utils import build_hf_headers

try:  # huggingface_hub 2.x talks HTTP through httpx2, a fork with its own errors.
    import httpx2 as _httpx2

    _TRANSIENT: tuple[type[BaseException], ...] = (
        httpx.TransportError,
        _httpx2.TransportError,
        OSError,
    )
except ImportError:  # pragma: no cover — older huggingface_hub
    _TRANSIENT = (httpx.TransportError, OSError)

logger = structlog.get_logger(__name__)

PARTIAL_SUFFIX = ".incomplete"
# Transient failures (DNS, reset connection, 5xx) retried within one job, with
# exponential backoff. A retry that made progress resets the count.
_MAX_ATTEMPTS = 6
_BACKOFF_S = 2.0
# The progress callback publishes to Redis: no more than this often.
_PROGRESS_EVERY_S = 0.5
# Parallel download: files this big or more, in chunks of this size, over this
# many connections (idle connections take the next pending chunk).
_PARALLEL_MIN_BYTES = 128 * 1024 * 1024
_CHUNK_BYTES = 64 * 1024 * 1024
_CONNECTIONS = 8
# Chunk progress is saved after this many new bytes (and when stopping).
_SAVE_EVERY_BYTES = 32 * 1024 * 1024

# ``(done_bytes, total_bytes)``; may raise to abort (cancellation).
ProgressFn = Callable[[int, int], None]


@dataclass(frozen=True)
class RepoFile:
    path: str
    size: int | None = None


def partial_path(dest: Path, etag: str) -> Path:
    """Stable partial file for *dest* at version *etag*."""
    tag = re.sub(r"[^A-Za-z0-9]", "", etag)[:16] or "noetag"
    return dest.with_name(f".{dest.name}.{tag}{PARTIAL_SUFFIX}")


def parts_path(part: Path) -> Path:
    """Chunk progress of a parallel download into *part*."""
    return part.with_name(part.name.removesuffix(PARTIAL_SUFFIX) + ".parts" + PARTIAL_SUFFIX)


def _stale_partials(dest: Path, keep: Path) -> list[Path]:
    if not dest.parent.is_dir():
        return []
    prefix = f".{dest.name}."
    keep_all = {keep, parts_path(keep)}
    return [
        p
        for p in dest.parent.iterdir()
        if p.name.startswith(prefix) and p.name.endswith(PARTIAL_SUFFIX) and p not in keep_all
    ]


def _disk_bytes(path: Path) -> int:
    """Space *path* takes on disk: a parallel partial is sparse until complete."""
    st = path.stat()
    blocks = getattr(st, "st_blocks", None)
    return min(st.st_size, blocks * 512) if blocks is not None else st.st_size


def partial_bytes(root: Path) -> int:
    """Bytes held in partial downloads under *root* (ours and ``huggingface_hub``'s)."""
    if not root.is_dir():
        return 0
    total = 0
    for path in root.rglob(f"*{PARTIAL_SUFFIX}"):
        try:
            if path.is_file() and not path.is_symlink():
                total += _disk_bytes(path)
        except OSError:
            continue
    return total


def remove_orphan_hub_partials(root: Path) -> int:
    """Delete ``huggingface_hub``'s own temporary files under *root*.

    They are named per process (``<hash>.<etag>.<random>.incomplete``) and the
    library never reuses them: one left by a killed process is dead weight.
    Downloads from this module do not write there. Returns the bytes freed.
    """
    cache = root / ".cache" / "huggingface"
    freed = 0
    if not cache.is_dir():
        return 0
    for path in cache.rglob(f"*{PARTIAL_SUFFIX}"):
        try:
            size = path.stat().st_size
            path.unlink()
            freed += size
        except OSError:
            continue
    return freed


def _already_downloaded(local_dir: Path, file: RepoFile, dest: Path, etag: str | None) -> bool:
    if not dest.is_file():
        return False
    meta = read_download_metadata(local_dir, file.path)
    if meta is not None and etag:
        return meta.etag == etag
    # No metadata (copied by hand, or an older layout): trust a matching size
    # rather than hashing tens of GB.
    return file.size is not None and dest.stat().st_size == file.size


def fetch_repo_files(
    repo_id: str,
    files: list[RepoFile],
    local_dir: Path,
    *,
    revision: str | None = None,
    token: str | None = None,
    progress: ProgressFn | None = None,
    client: httpx.Client | None = None,
) -> None:
    """Download *files* of *repo_id* into *local_dir*, resuming partial files.

    Blocking: run it in a thread. Raises on a permanent failure; transient
    network errors are retried (resuming) up to ``_MAX_ATTEMPTS`` times.
    """
    total = sum(f.size or 0 for f in files)
    state = {"done": 0, "last": 0.0}

    def _report(force: bool = False) -> None:
        if progress is None:
            return
        now = time.monotonic()
        if force or now - state["last"] >= _PROGRESS_EVERY_S:
            state["last"] = now
            progress(state["done"], total)

    own_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=20.0))
    try:
        for file in files:
            _fetch_one(repo_id, file, local_dir, revision, token, http, state, _report)
        _report(force=True)
    finally:
        if own_client:
            http.close()


def _fetch_one(
    repo_id: str,
    file: RepoFile,
    local_dir: Path,
    revision: str | None,
    token: str | None,
    http: httpx.Client,
    state: dict,
    report: Callable[..., None],
) -> None:
    dest = local_dir / file.path
    url = hf_hub_url(repo_id, file.path, revision=revision)
    meta = _with_retries(
        lambda: get_hf_file_metadata(url, token=token), what=f"{repo_id}/{file.path}"
    )
    etag = meta.etag or ""
    size = meta.size if meta.size is not None else file.size
    if _already_downloaded(local_dir, RepoFile(file.path, size), dest, etag or None):
        state["done"] += size or 0
        report()
        return

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = partial_path(dest, etag)
    # A partial from an older version of the file cannot be continued.
    for stale in _stale_partials(dest, part):
        stale.unlink(missing_ok=True)
    if size is not None and size >= _PARALLEL_MIN_BYTES:
        done_before = state["done"]
        try:
            _fetch_parallel(url, part, size, token, http, state, report, file.path)
        except _NoRangeSupport:
            state["done"] = done_before
            # The server ignores Range: a single stream from the start.
            parts_path(part).unlink(missing_ok=True)
            part.unlink(missing_ok=True)
        else:
            _finish(local_dir, file, dest, part, size, meta, etag, state, report)
            return
    part.touch(exist_ok=True)
    base_done = state["done"]

    attempts = 0
    while True:
        offset = part.stat().st_size if part.exists() else 0
        if size is not None and offset > size:
            part.unlink()
            offset = 0
        state["done"] = base_done + offset
        if size is not None and offset == size:
            break
        try:
            _stream_into(url, part, offset, token, http, state, report)
            if size is None or part.stat().st_size == size:
                break
            # The server closed early without an error: resume from there.
            raise _RetryableStatus(f"connection closed at {part.stat().st_size} of {size} bytes")
        except (httpx.TransportError, _RetryableStatus) as exc:
            grew = part.exists() and part.stat().st_size > offset
            attempts = 0 if grew else attempts + 1
            if attempts >= _MAX_ATTEMPTS:
                raise RuntimeError(f"{file.path}: {exc}") from exc
            delay = _BACKOFF_S * (2 ** max(0, attempts - 1))
            logger.info(
                "hf_download_retry",
                repo_id=repo_id,
                file=file.path,
                offset=part.stat().st_size if part.exists() else 0,
                delay_s=delay,
                error=str(exc),
            )
            time.sleep(delay)

    _finish(local_dir, file, dest, part, size, meta, etag, state, report, base_done)


def _finish(local_dir, file, dest, part, size, meta, etag, state, report, base_done=None) -> None:
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{file.path}: downloaded {part.stat().st_size} bytes, expected {size}")
    os.replace(part, dest)
    parts_path(part).unlink(missing_ok=True)
    if meta.commit_hash and etag:
        write_download_metadata(local_dir, file.path, meta.commit_hash, etag)
    if base_done is not None:
        state["done"] = base_done + (size or dest.stat().st_size)
    report()


class _NoRangeSupport(Exception):
    pass


def _load_chunks(part: Path, size: int) -> list[list[int]]:
    """``[[pos, end], ...]`` still to fetch, from the saved progress.

    No saved progress but a partial file: it is a single-stream download
    (older version, or a small server) and holds a contiguous prefix.
    """
    saved = parts_path(part)
    if saved.is_file() and part.is_file():
        try:
            data = json.loads(saved.read_text())
            if data.get("size") == size:
                return [[int(a), int(b)] for a, b in data["chunks"]]
        except (ValueError, KeyError, TypeError):
            pass
    start = part.stat().st_size if part.is_file() else 0
    if start > size:
        start = 0
    return [[a, min(size, a + _CHUNK_BYTES)] for a in range(start, size, _CHUNK_BYTES)]


def _save_chunks(part: Path, size: int, chunks: list[list[int]]) -> None:
    saved = parts_path(part)
    tmp = saved.with_name(saved.name + ".tmp")
    tmp.write_text(json.dumps({"size": size, "chunks": [c for c in chunks if c[0] < c[1]]}))
    os.replace(tmp, saved)


def _fetch_parallel(
    url: str,
    part: Path,
    size: int,
    token: str | None,
    http: httpx.Client,
    state: dict,
    report: Callable[..., None],
    name: str,
) -> None:
    """Fill *part* (preallocated, sparse) chunk by chunk over parallel connections."""
    chunks = _load_chunks(part, size)
    lock = threading.Lock()
    stop = threading.Event()
    base_done = state["done"]
    pending = sum(b - a for a, b in chunks)
    state["done"] = base_done + size - pending
    unsaved = {"bytes": 0}
    # Progress first, then the file: a crash in between leaves both consistent.
    _save_chunks(part, size, chunks)
    fd = os.open(part, os.O_CREAT | os.O_WRONLY, 0o644)
    queue = list(range(len(chunks)))

    def save() -> None:
        _save_chunks(part, size, chunks)
        unsaved["bytes"] = 0

    def worker() -> None:
        while not stop.is_set():
            with lock:
                if not queue:
                    return
                idx = queue.pop(0)
            _fetch_chunk(idx)

    def _fetch_chunk(idx: int) -> None:
        chunk = chunks[idx]
        attempts = 0
        while chunk[0] < chunk[1] and not stop.is_set():
            before = chunk[0]
            try:
                headers = build_hf_headers(token=token)
                headers["Range"] = f"bytes={chunk[0]}-{chunk[1] - 1}"
                with http.stream("GET", url, headers=headers) as resp:
                    if resp.status_code >= 500 or resp.status_code == 429:
                        raise _RetryableStatus(f"HTTP {resp.status_code} from {resp.url.host}")
                    resp.raise_for_status()
                    if resp.status_code != 206:
                        raise _NoRangeSupport
                    for data in resp.iter_bytes():
                        if stop.is_set():
                            return
                        data = data[: chunk[1] - chunk[0]]
                        os.pwrite(fd, data, chunk[0])
                        with lock:
                            chunk[0] += len(data)
                            state["done"] += len(data)
                            unsaved["bytes"] += len(data)
                            if unsaved["bytes"] >= _SAVE_EVERY_BYTES:
                                save()
                            report()
                        if chunk[0] >= chunk[1]:
                            break
                if chunk[0] < chunk[1]:
                    raise _RetryableStatus(
                        f"connection closed at {chunk[0]} of chunk end {chunk[1]}"
                    )
            except (httpx.TransportError, _RetryableStatus) as exc:
                attempts = 0 if chunk[0] > before else attempts + 1
                if attempts >= _MAX_ATTEMPTS:
                    raise RuntimeError(f"{name}: {exc}") from exc
                delay = _BACKOFF_S * (2 ** max(0, attempts - 1))
                logger.info(
                    "hf_download_retry", file=name, offset=chunk[0], delay_s=delay, error=str(exc)
                )
                if stop.wait(delay):
                    return

    errors: list[BaseException] = []

    def guarded() -> None:
        try:
            worker()
        except BaseException as exc:  # noqa: BLE001 — cancellation is a BaseException too
            with lock:
                errors.append(exc)
            stop.set()

    try:
        os.ftruncate(fd, size)
        n = max(1, min(_CONNECTIONS, len(chunks)))
        with ThreadPoolExecutor(n, thread_name_prefix="hf-dl") as pool:
            for _ in range(n):
                pool.submit(guarded)
    finally:
        os.close(fd)
        with lock:
            save()
    if errors:
        raise errors[0]
    if any(a < b for a, b in chunks):  # pragma: no cover — every worker returned early
        raise RuntimeError(f"{name}: download stopped with chunks pending")


class _RetryableStatus(Exception):
    pass


def _stream_into(
    url: str,
    part: Path,
    offset: int,
    token: str | None,
    http: httpx.Client,
    state: dict,
    report: Callable[..., None],
) -> None:
    headers = build_hf_headers(token=token)
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with http.stream("GET", url, headers=headers) as resp:
        if resp.status_code == 416 and offset:
            # Nothing left past ``offset``: the size check decides.
            return
        if resp.status_code >= 500 or resp.status_code == 429:
            raise _RetryableStatus(f"HTTP {resp.status_code} from {resp.url.host}")
        resp.raise_for_status()
        if offset and resp.status_code != 206:
            # The server ignored the Range header: start over.
            state["done"] -= offset
            mode = "wb"
        else:
            mode = "ab"
        with part.open(mode) as out:
            # As the network delivers them (not re-buffered into big chunks):
            # what arrived before a cut is on disk and is not fetched again.
            for chunk in resp.iter_bytes():
                out.write(chunk)
                state["done"] += len(chunk)
                report()


def _with_retries(fn: Callable, what: str):
    attempts = 0
    while True:
        try:
            return fn()
        except _TRANSIENT as exc:
            attempts += 1
            if attempts >= _MAX_ATTEMPTS:
                raise
            delay = _BACKOFF_S * (2 ** (attempts - 1))
            logger.info("hf_metadata_retry", what=what, delay_s=delay, error=str(exc))
            time.sleep(delay)
