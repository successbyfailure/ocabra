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
renamed into place once complete. The local metadata ``huggingface_hub`` keeps
(``.cache/huggingface/download``) is written the same way it would, so its own
change check (updates) keeps working on folders filled from here.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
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


def _stale_partials(dest: Path, keep: Path) -> list[Path]:
    if not dest.parent.is_dir():
        return []
    prefix = f".{dest.name}."
    return [
        p
        for p in dest.parent.iterdir()
        if p.name.startswith(prefix) and p.name.endswith(PARTIAL_SUFFIX) and p != keep
    ]


def partial_bytes(root: Path) -> int:
    """Bytes held in partial downloads under *root* (ours and ``huggingface_hub``'s)."""
    if not root.is_dir():
        return 0
    total = 0
    for path in root.rglob(f"*{PARTIAL_SUFFIX}"):
        try:
            if path.is_file() and not path.is_symlink():
                total += path.stat().st_size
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

    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{file.path}: downloaded {part.stat().st_size} bytes, expected {size}")
    os.replace(part, dest)
    if meta.commit_hash and etag:
        write_download_metadata(local_dir, file.path, meta.commit_hash, etag)
    state["done"] = base_done + (size or dest.stat().st_size)
    report()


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
