"""Hugging Face GGUF variants and resumable downloads (tester report 2026-12-21).

Bug A (backends#40): non-models offered as variants, split builds downloaded
without their other parts, duplicate labels, non-models registered.
Bug B (backends#42): downloads that could not resume, partial files counted
against the free-space threshold, restarts that dropped running downloads,
late progress overwriting a failure, DNS failures flooding the log.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import structlog

from ocabra.api.internal import downloads
from ocabra.api.internal.downloads import DownloadManager
from ocabra.registry import hf_fetch
from ocabra.registry.huggingface import HuggingFaceRegistry
from ocabra.schemas.registry import DownloadJob

GB = 1024**3

# Layout of ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF (trimmed) plus the other
# kinds of non-model GGUF the tester ran into.
REPO_FILES = {
    "README.md": 23_322,
    "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf": 16 * GB,
    "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf": 18 * GB,
    "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf": 14 * GB,
    "mmproj-Qwen4-35B-A3B-BF16.gguf": 1 * GB,
    "mtp-patch/mtp-patch-20261207.json": 18_053,
    "ngram/Qwen4-35B-A3B-ngram-BF16.gguf": 40 * GB,
    "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf": 21 * GB,
    "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q3_K.rco-allocation.txt": 30_000,
    "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL.rco-allocation.txt": 30_000,
    "gemma-4-E4B-it-assistant-Q8_0.gguf": 1 * GB,
    "Other-Model-Q8_0-00002-of-00002.gguf": 3 * GB,
    "draft/Qwen4-0.6B-draft-Q8_0.gguf": 1 * GB,
}


def _info(files: dict[str, int]) -> SimpleNamespace:
    return SimpleNamespace(
        id="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        sha="abc123",
        pipeline_tag="text-generation",
        library_name=None,
        tags=["gguf"],
        siblings=[SimpleNamespace(rfilename=n, size=s) for n, s in files.items()],
    )


# ── Bug A: variants ──────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_variants_offer_only_main_models_with_every_part(monkeypatch) -> None:
    monkeypatch.setattr("ocabra.registry.huggingface.model_info", lambda **_: _info(REPO_FILES))
    variants = await HuggingFaceRegistry().get_variants("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF")

    artifacts = {v.artifact for v in variants}
    assert artifacts == {
        "Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf",
        "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf",
        "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf",
    }
    # One variant per n-gram table for each build, every label distinct.
    assert len(variants) == 6
    assert len({v.label for v in variants}) == 6
    xl = [v for v in variants if "Q3_K_XL" in v.artifact]
    assert all(v.quantization == "Q3_K_XL" for v in xl)
    q8 = next(v for v in xl if "Q8_0" in v.label)
    assert q8.files == [
        "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    ]
    assert q8.companion_files == ["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]
    assert q8.size_gb == pytest.approx(39.0)
    assert all(v.installable for v in variants)
    # Smallest table first, so the default is the cheaper download.
    assert sum(v.is_default for v in variants) == 1
    assert "Q8_0" in next(v for v in variants if v.is_default).label


@pytest.mark.asyncio
async def test_split_parts_are_found_in_subfolders_and_missing_ones_flagged(monkeypatch) -> None:
    files = {
        "M-Q4_K_M-00001-of-00003.gguf": 5 * GB,
        "parts/M-Q4_K_M-00002-of-00003.gguf": 5 * GB,
        "M-Q4_K_M-00003-of-00003.gguf": 5 * GB,
        "N-Q8_0-00001-of-00002.gguf": 5 * GB,
    }
    monkeypatch.setattr("ocabra.registry.huggingface.model_info", lambda **_: _info(files))
    variants = {v.artifact: v for v in await HuggingFaceRegistry().get_variants("org/m")}

    m = variants["M-Q4_K_M-00001-of-00003.gguf"]
    assert m.installable and m.label == "Q4_K_M (3 partes)"
    assert m.files == [
        "M-Q4_K_M-00001-of-00003.gguf",
        "parts/M-Q4_K_M-00002-of-00003.gguf",
        "M-Q4_K_M-00003-of-00003.gguf",
    ]
    n = variants["N-Q8_0-00001-of-00002.gguf"]
    assert n.installable is False
    assert "2" in (n.compatibility_reason or "")


@pytest.mark.asyncio
async def test_download_fetches_every_part_links_the_table_and_nothing_else(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("ocabra.registry.huggingface.model_info", lambda **_: _info(REPO_FILES))
    fetched: list[str] = []

    def fake_fetch(repo_id, files, local_dir, **kwargs):
        for f in files:
            fetched.append(f.path)
            (local_dir / f.path).parent.mkdir(parents=True, exist_ok=True)
            (local_dir / f.path).write_bytes(b"x")

    monkeypatch.setattr("ocabra.registry.huggingface.fetch_repo_files", fake_fetch)
    artifact = "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf"
    await HuggingFaceRegistry().download(
        repo_id="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        target_dir=tmp_path,
        progress_callback=lambda *_: None,
        artifact=artifact,
        companion_files=["ngram/Qwen4-35B-A3B-ngram-BF16.gguf"],
    )

    # Only this build: no other build's allocation table, no MTP patch.
    assert sorted(fetched) == sorted([artifact, "ngram/Qwen4-35B-A3B-ngram-BF16.gguf", "README.md"])
    part2 = tmp_path / "Qwen4-35B-A3B-GSQ-RCO-Q3_K_XL-00002-of-00002.gguf"
    assert part2.is_symlink()
    assert os.readlink(part2) == "ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
    assert part2.resolve() == (tmp_path / "ngram/Qwen4-35B-A3B-ngram-BF16.gguf").resolve()


@pytest.mark.asyncio
async def test_download_without_table_choice_still_brings_the_missing_part(
    monkeypatch, tmp_path: Path
) -> None:
    # An API client (or an older panel) that only sends the artifact.
    monkeypatch.setattr("ocabra.registry.huggingface.model_info", lambda **_: _info(REPO_FILES))
    fetched: list[str] = []
    monkeypatch.setattr(
        "ocabra.registry.huggingface.fetch_repo_files",
        lambda repo_id, files, local_dir, **kw: fetched.extend(f.path for f in files),
    )
    await HuggingFaceRegistry().download(
        repo_id="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        target_dir=tmp_path,
        progress_callback=lambda *_: None,
        artifact="Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf",
    )
    assert "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" in fetched


def _job(**over) -> DownloadJob:
    base = dict(
        job_id="j1",
        source="huggingface",
        model_ref="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        artifact="Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf",
        status="queued",
        progress_pct=0.0,
        speed_mb_s=None,
        eta_seconds=None,
        error=None,
        started_at="2026-12-21T00:00:00Z",
        completed_at=None,
    )
    return DownloadJob(**{**base, **over})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "artifact",
    [
        "mmproj-Qwen4-35B-A3B-BF16.gguf",
        "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        "Other-Model-Q8_0-00002-of-00002.gguf",
        "gemma-4-E4B-it-assistant-Q8_0.gguf",
    ],
)
async def test_non_models_are_not_registered(artifact: str) -> None:
    manager = DownloadManager()
    mm = SimpleNamespace(get_state=AsyncMock(return_value=None), add_model=AsyncMock())
    manager._app = SimpleNamespace(state=SimpleNamespace(model_manager=mm))
    manager._hf_registry.infer_backend_for_repo = AsyncMock(return_value="llamacpp_mks")

    warnings = await manager._auto_register_model(_job(artifact=artifact))

    mm.add_model.assert_not_awaited()
    assert warnings and "no se registra" in warnings[0]


@pytest.mark.asyncio
async def test_endpoint_forwards_companion_files(monkeypatch) -> None:
    captured = {}

    async def fake_enqueue(**kwargs):
        captured.update(kwargs)
        return _job()

    monkeypatch.setattr(downloads.download_manager, "enqueue", fake_enqueue)
    await downloads.enqueue_download(
        downloads.DownloadCreateRequest(
            source="huggingface",
            model_ref="org/x",
            artifact="X-00001-of-00002.gguf",
            companion_files=["ngram/t.gguf"],
        ),
        _user=None,
    )
    assert captured["companion_files"] == ["ngram/t.gguf"]


# ── Bug B: resumable fetch ───────────────────────────────────────────────────


def _patch_metadata(monkeypatch, size: int, etag: str = "etag1") -> None:
    monkeypatch.setattr(
        hf_fetch,
        "get_hf_file_metadata",
        lambda url, token=None: SimpleNamespace(etag=etag, size=size, commit_hash="c0ffee"),
    )
    monkeypatch.setattr(hf_fetch, "_BACKOFF_S", 0.0)


def test_fetch_continues_a_partial_file_with_range(monkeypatch, tmp_path: Path) -> None:
    payload = bytes(range(256)) * 40
    _patch_metadata(monkeypatch, len(payload))
    dest = tmp_path / "model.gguf"
    partial = hf_fetch.partial_path(dest, "etag1")
    partial.write_bytes(payload[:3000])
    ranges: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("Range")
        ranges.append(rng)
        start = int(rng.removeprefix("bytes=").rstrip("-")) if rng else 0
        return httpx.Response(206 if rng else 200, content=payload[start:])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("model.gguf", len(payload))], tmp_path, client=client
        )

    assert ranges == ["bytes=3000-"]
    assert dest.read_bytes() == payload
    assert not partial.exists()


class _CutStream(httpx.SyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __iter__(self):
        yield self._data
        raise httpx.ReadError("connection reset")


def test_fetch_resumes_after_a_cut_connection(monkeypatch, tmp_path: Path) -> None:
    payload = b"a" * 5000 + b"b" * 5000
    _patch_metadata(monkeypatch, len(payload))
    ranges: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        rng = request.headers.get("Range")
        ranges.append(rng)
        if rng is None:
            return httpx.Response(200, stream=_CutStream(payload[:4000]))
        start = int(rng.removeprefix("bytes=").rstrip("-"))
        return httpx.Response(206, content=payload[start:])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("m.gguf", len(payload))], tmp_path, client=client
        )

    assert ranges == [None, "bytes=4000-"]
    assert (tmp_path / "m.gguf").read_bytes() == payload


def test_fetch_keeps_the_partial_when_cancelled(monkeypatch, tmp_path: Path) -> None:
    payload = b"z" * 20000
    _patch_metadata(monkeypatch, len(payload))
    monkeypatch.setattr(hf_fetch, "_PROGRESS_EVERY_S", 0.0)

    def progress(done: int, total: int) -> None:
        if done >= 5000:
            raise asyncio.CancelledError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(asyncio.CancelledError):
            hf_fetch.fetch_repo_files(
                "org/x",
                [hf_fetch.RepoFile("m.gguf", len(payload))],
                tmp_path,
                client=client,
                progress=progress,
            )
    partial = hf_fetch.partial_path(tmp_path / "m.gguf", "etag1")
    assert partial.stat().st_size >= 5000
    assert not (tmp_path / "m.gguf").exists()


# ── Bug B: free space, restarts, late progress ───────────────────────────────


@pytest.mark.asyncio
async def test_own_partial_bytes_do_not_count_against_free_space(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(downloads.settings, "models_dir", str(tmp_path))
    monkeypatch.setattr(downloads.settings, "download_min_free_gb", 30)
    manager = DownloadManager()
    job = _job()
    target = manager._hf_download_dir(job)
    target.mkdir(parents=True)
    # 8 GB already downloaded by this job. The file is sparse so the test does
    # not write 8 GB; the disk-usage reading is told it is all real.
    with hf_fetch.partial_path(target / job.artifact, "etag1").open("wb") as fh:
        fh.truncate(8 * GB)
    monkeypatch.setattr(hf_fetch, "_disk_bytes", lambda p: p.stat().st_size)
    # A dead temporary file left by huggingface_hub in a killed process.
    orphan = target / ".cache" / "huggingface" / "download" / "x.etag.1234abcd.incomplete"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"dead")
    monkeypatch.setattr(downloads.shutil, "disk_usage", lambda _p: SimpleNamespace(free=25 * GB))
    manager._hf_registry.download = AsyncMock()
    manager._auto_register_model = AsyncMock(return_value=[])
    manager._refresh_registry_metadata = AsyncMock()
    published: list[DownloadJob] = []
    manager._save_and_publish = AsyncMock(side_effect=published.append)

    await manager._execute_job(job)

    # 25 GB free + 8 GB of its own partial >= 30: it goes ahead.
    assert published[-1].status == "completed", published[-1].error
    manager._hf_registry.download.assert_awaited_once()
    assert not orphan.exists()


@pytest.mark.asyncio
async def test_restart_requeues_interrupted_hf_downloads(monkeypatch) -> None:
    manager = DownloadManager()
    jobs = [
        _job(job_id="hf", status="downloading", progress_pct=40.0),
        _job(job_id="tired", status="downloading", auto_resumes=3),
        _job(
            job_id="oll",
            source="ollama",
            model_ref="gemma4:e4b",
            artifact=None,
            status="downloading",
        ),
    ]
    manager.list_jobs = AsyncMock(return_value=jobs)
    saved: list[DownloadJob] = []
    manager._save_and_publish = AsyncMock(side_effect=saved.append)
    pushed: list[dict] = []

    async def fake_lpush(queue, data):
        pushed.append(data)

    monkeypatch.setattr(downloads, "lpush", fake_lpush)

    await manager._cleanup_stale_jobs()

    by_id = {j.job_id: j for j in saved}
    assert by_id["hf"].status == "queued"
    assert by_id["hf"].auto_resumes == 1
    assert by_id["hf"].progress_pct == 40.0
    assert pushed == [{"job_id": "hf"}]
    assert by_id["tired"].status == "failed"
    assert by_id["oll"].status == "failed"


@pytest.mark.asyncio
async def test_shutdown_leaves_the_job_downloading_for_the_next_start() -> None:
    manager = DownloadManager()
    started = asyncio.Event()

    async def slow_download(**_kw):
        started.set()
        await asyncio.sleep(30)

    manager._hf_registry.download = slow_download
    saved: list[DownloadJob] = []
    manager._save_and_publish = AsyncMock(side_effect=saved.append)
    task = asyncio.create_task(manager._execute_job(_job()))
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert saved[-1].status == "downloading"


@pytest.mark.asyncio
async def test_late_progress_does_not_overwrite_a_failure() -> None:
    manager = DownloadManager()

    async def failing_download(progress_callback, **_kw):
        # Progress reported from the download thread, then the failure.
        await asyncio.to_thread(progress_callback, 50.0, 10.0)
        raise RuntimeError("Temporary failure in name resolution")

    manager._hf_registry.download = failing_download
    saved: list[DownloadJob] = []

    async def save(job: DownloadJob) -> None:
        if job.status == "downloading" and job.progress_pct:
            await asyncio.sleep(0.02)  # Redis round trip of the progress update
        saved.append(job)

    manager._save_and_publish = save

    await manager._execute_job(_job())
    await asyncio.sleep(0.1)  # let the scheduled progress update finish

    assert saved[-1].status == "failed"


# ── Bug B: DNS log throttle ──────────────────────────────────────────────────


def test_dns_failures_are_logged_once_per_interval() -> None:
    from ocabra.core.log_throttle import DnsFailureThrottle

    now = [0.0]
    throttle = DnsFailureThrottle(interval_s=300, clock=lambda: now[0])

    def emit(event: str, **kw):
        try:
            return throttle(None, "warning", {"event": event, **kw})
        except structlog.DropEvent:
            return None

    err = "[Errno -3] Temporary failure in name resolution"
    assert emit("hf_metadata_failed", error=err) is not None
    assert emit("hf_metadata_failed", error=err) is None
    assert emit("hf_metadata_failed", error=err) is None
    # Other errors are never throttled.
    assert emit("hf_metadata_failed", error="HTTP 500") is not None
    assert emit("hf_metadata_failed", error="HTTP 500") is not None
    now[0] = 301.0
    again = emit("hf_metadata_failed", error=err)
    assert again is not None and again["dns_repeats_suppressed"] == 2


def test_dns_failures_in_exceptions_and_stdlib_records_are_throttled() -> None:
    import socket

    from ocabra.core.log_throttle import DnsFailureThrottle, DnsLogFilter

    throttle = DnsFailureThrottle(interval_s=300, clock=lambda: 0.0)
    exc = RuntimeError("fetch failed")
    exc.__cause__ = socket.gaierror(-3, "Temporary failure in name resolution")
    assert throttle(None, "error", {"event": "peer_poll", "exc_info": exc})
    with pytest.raises(structlog.DropEvent):
        throttle(None, "error", {"event": "peer_poll", "exc_info": exc})

    flt = DnsLogFilter(throttle)

    def record(msg: str) -> logging.LogRecord:
        return logging.LogRecord("huggingface_hub", logging.WARNING, __file__, 1, msg, None, None)

    assert flt.filter(record("Temporary failure in name resolution")) is True
    assert flt.filter(record("Temporary failure in name resolution")) is False
    assert flt.filter(record("something else")) is True


def test_a_main_model_that_carries_its_own_mtp_layer_stays_a_model():
    """Repos name main GGUFs "...-MTP-Q4_K_M.gguf" when the MTP layer is inside:
    hiding them as draft heads left those repos with nothing to install."""
    from ocabra.registry.gguf_files import companion_kind, is_main_gguf

    assert is_main_gguf("Qwen3.8-27B-Here-Uncen-NEO-CODER-MAX-MTP-Q4_K_M.gguf")
    assert companion_kind("MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf") == "draft"
    assert companion_kind("mtp-Qwen4-35B-A3B-BF16.gguf") == "draft"
    assert companion_kind("dflash-Qwen4-35B-A3B-Q8_0.unsloth.gguf") == "draft"
    assert companion_kind("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf") == "table"
    assert companion_kind("mmproj-Qwen4-35B-A3B-BF16.gguf") == "projector"


# ── Parallel chunked download ────────────────────────────────────────────────


def _parallel_small(monkeypatch, chunk: int = 1000) -> None:
    monkeypatch.setattr(hf_fetch, "_PARALLEL_MIN_BYTES", 1)
    monkeypatch.setattr(hf_fetch, "_CHUNK_BYTES", chunk)
    monkeypatch.setattr(hf_fetch, "_SAVE_EVERY_BYTES", 1)


def _range_of(request: httpx.Request) -> tuple[int, int] | None:
    rng = request.headers.get("Range")
    if rng is None:
        return None
    a, b = rng.removeprefix("bytes=").split("-")
    return int(a), int(b)


def _ranged_handler(payload: bytes, served: list):
    def handler(request: httpx.Request) -> httpx.Response:
        a, b = _range_of(request)
        served.append((a, b))
        return httpx.Response(206, content=payload[a : b + 1])

    return handler


def test_a_big_file_is_fetched_in_chunks_over_parallel_connections(monkeypatch, tmp_path) -> None:
    payload = bytes(range(251)) * 40  # 10040 bytes → 11 chunks of 1000
    _patch_metadata(monkeypatch, len(payload))
    _parallel_small(monkeypatch)
    served: list = []
    with httpx.Client(transport=httpx.MockTransport(_ranged_handler(payload, served))) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("m.gguf", len(payload))], tmp_path, client=client
        )
    assert (tmp_path / "m.gguf").read_bytes() == payload
    assert sorted(served) == [(a, min(a + 1000, len(payload)) - 1) for a in range(0, 10040, 1000)]
    assert not list(tmp_path.glob(f".*{hf_fetch.PARTIAL_SUFFIX}"))


def test_a_cut_chunk_continues_from_where_it_stopped(monkeypatch, tmp_path) -> None:
    payload = b"a" * 3000 + b"b" * 3000
    _patch_metadata(monkeypatch, len(payload))
    _parallel_small(monkeypatch, chunk=3000)
    served: list = []
    cut = {"done": False}

    def handler(request: httpx.Request) -> httpx.Response:
        a, b = _range_of(request)
        served.append((a, b))
        if a == 3000 and not cut["done"]:
            cut["done"] = True
            return httpx.Response(206, stream=_CutStream(payload[3000:4200]))
        return httpx.Response(206, content=payload[a : b + 1])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("m.gguf", len(payload))], tmp_path, client=client
        )
    assert (tmp_path / "m.gguf").read_bytes() == payload
    assert (4200, 5999) in served


def test_a_cancelled_parallel_download_resumes_without_fetching_again(
    monkeypatch, tmp_path
) -> None:
    payload = bytes(range(256)) * 32  # 8192 bytes, 8 chunks
    _patch_metadata(monkeypatch, len(payload))
    _parallel_small(monkeypatch, chunk=1024)
    monkeypatch.setattr(hf_fetch, "_CONNECTIONS", 1)
    monkeypatch.setattr(hf_fetch, "_PROGRESS_EVERY_S", 0.0)

    def progress(done: int, total: int) -> None:
        if done >= 3000:
            raise asyncio.CancelledError

    first: list = []
    with httpx.Client(transport=httpx.MockTransport(_ranged_handler(payload, first))) as client:
        with pytest.raises(asyncio.CancelledError):
            hf_fetch.fetch_repo_files(
                "org/x",
                [hf_fetch.RepoFile("m.gguf", len(payload))],
                tmp_path,
                client=client,
                progress=progress,
            )
    part = hf_fetch.partial_path(tmp_path / "m.gguf", "etag1")
    assert part.exists() and hf_fetch.parts_path(part).exists()

    second: list = []
    with httpx.Client(transport=httpx.MockTransport(_ranged_handler(payload, second))) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("m.gguf", len(payload))], tmp_path, client=client
        )
    assert (tmp_path / "m.gguf").read_bytes() == payload
    assert sum(b - a + 1 for a, b in second) <= len(payload) - 3000
    assert not hf_fetch.parts_path(part).exists()


def test_a_server_without_range_falls_back_to_one_stream(monkeypatch, tmp_path) -> None:
    payload = b"q" * 5000
    _patch_metadata(monkeypatch, len(payload))
    _parallel_small(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=payload)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("m.gguf", len(payload))], tmp_path, client=client
        )
    assert (tmp_path / "m.gguf").read_bytes() == payload


def test_a_single_stream_partial_is_continued_in_parallel(monkeypatch, tmp_path) -> None:
    payload = bytes(range(200)) * 30  # 6000
    _patch_metadata(monkeypatch, len(payload))
    _parallel_small(monkeypatch)
    hf_fetch.partial_path(tmp_path / "m.gguf", "etag1").write_bytes(payload[:2500])
    served: list = []
    with httpx.Client(transport=httpx.MockTransport(_ranged_handler(payload, served))) as client:
        hf_fetch.fetch_repo_files(
            "org/x", [hf_fetch.RepoFile("m.gguf", len(payload))], tmp_path, client=client
        )
    assert (tmp_path / "m.gguf").read_bytes() == payload
    assert min(a for a, _ in served) == 2500


def test_a_sparse_partial_counts_only_what_is_on_disk(tmp_path) -> None:
    part = hf_fetch.partial_path(tmp_path / "m.gguf", "etag1")
    with part.open("wb") as fh:
        fh.write(b"x" * 4096)
        fh.truncate(1024 * 1024 * 1024)
    assert hf_fetch.partial_bytes(tmp_path) < 64 * 1024 * 1024
