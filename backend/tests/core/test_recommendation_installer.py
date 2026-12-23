"""The one-click chain of a «Get models» recommendation (backends#48):
backend already installed, backend missing, failure half-way and retry."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

from ocabra.core import model_recommendations as recs
from ocabra.core.backend_installer import BackendInstallStatus
from ocabra.core.recommendation_installer import RecommendationInstaller

TABLE = recs.load_table()


def _row(row_id: str):
    return next(r for r in TABLE.recommendations if r.id == row_id)


class FakeBackendInstaller:
    def __init__(self, installed: set[str], fail: set[str] | None = None) -> None:
        self.states = {
            name: SimpleNamespace(
                backend_type=name,
                install_status=BackendInstallStatus.INSTALLED
                if name in installed
                else BackendInstallStatus.NOT_INSTALLED,
                install_progress=None,
                install_detail=None,
                error=None,
            )
            for name in ("llamacpp_mks", "llama_cpp", "rustingstrata")
        }
        self.fail = set(fail or ())
        self.calls: list[tuple[str, str | None]] = []

    def get_state(self, name: str):
        return self.states[name]

    async def install(self, name: str, method: str = "auto", flavor: str | None = None):
        self.calls.append((name, flavor))
        state = self.states[name]
        state.install_status = BackendInstallStatus.INSTALLING
        state.install_progress, state.install_detail = 40.0, "Descargando la imagen"
        yield state
        if name in self.fail:
            state.install_status = BackendInstallStatus.ERROR
            state.error = "no hay imagen publicada"
        else:
            state.install_status = BackendInstallStatus.INSTALLED
        state.install_progress = None
        yield state


class FakeModelManager:
    def __init__(self, registered: set[str] | None = None) -> None:
        self.registered = set(registered or ())

    async def get_state(self, model_id: str):
        return SimpleNamespace(model_id=model_id) if model_id in self.registered else None


class FakeDownloads:
    """Download queue: each job goes downloading → (completed | failed); a
    completed one registers the model, as DownloadManager._auto_register_model."""

    def __init__(self, mm: FakeModelManager, outcomes: list[str]) -> None:
        self.mm = mm
        self.outcomes = list(outcomes)
        self.jobs: dict[str, SimpleNamespace] = {}
        self.enqueued: list[dict] = []
        self._ids = itertools.count(1)

    async def enqueue(self, **kwargs):
        self.enqueued.append(kwargs)
        job = SimpleNamespace(
            job_id=f"job{next(self._ids)}",
            model_ref=kwargs["model_ref"],
            artifact=kwargs["artifact"],
            register_config=kwargs["register_config"],
            status="queued",
            progress_pct=0.0,
            speed_mb_s=None,
            eta_seconds=None,
            error=None,
            setup_warnings=[],
            outcome=self.outcomes.pop(0),
        )
        self.jobs[job.job_id] = job
        return job

    async def get_job(self, job_id: str):
        job = self.jobs[job_id]
        if job.status == "queued":
            job.status, job.progress_pct, job.speed_mb_s = "downloading", 50.0, 80.0
        elif job.status == "downloading":
            if job.outcome == "completed":
                job.status, job.progress_pct = "completed", 100.0
                key = job.register_config["model_key"]
                self.mm.registered.add(f"{job.register_config['default_backend']}/{key}")
                job.setup_warnings = ["Peldaño «1660 · 32k» con expertos en RAM."]
            else:
                job.status, job.error = "failed", "Connection reset by peer"
        return job

    async def list_jobs(self):
        return list(self.jobs.values())


def _runner(installer, mm, downloads) -> RecommendationInstaller:
    return RecommendationInstaller(
        SimpleNamespace(model_manager=mm), installer, downloads, poll_s=0
    )


def _status(run) -> dict[str, str]:
    return {s.key: s.status for s in run.steps}


async def test_backend_ya_instalado_no_se_reinstala_y_el_modelo_queda_listo() -> None:
    row = _row("qwen3.6-35b-a3b-ud-q4km--rustingstrata")
    installer = FakeBackendInstaller(installed={"rustingstrata"})
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["completed"])
    runner = _runner(installer, mm, downloads)

    runner.start(row)
    run = await runner.wait(row.id)

    assert run.status == "done", run.error
    assert installer.calls == []
    assert _status(run) == {
        "backend:rustingstrata": "skipped",
        "download": "done",
        "register": "done",
    }
    sent = downloads.enqueued[0]
    assert sent["model_ref"] == "unsloth/Qwen3.6-35B-A3B-GGUF"
    assert sent["artifact"] == "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"
    assert sent["register_config"]["default_backend"] == "rustingstrata"
    assert sent["register_config"]["load_policy"] == "on_demand"
    assert run.download.status == "completed"
    assert run.warnings == ["Peldaño «1660 · 32k» con expertos en RAM."]
    assert "rustingstrata/qwen3.6-35b-a3b-ud-q4_k_m" in mm.registered


async def test_backend_que_falta_se_instala_con_su_flavor_antes_de_descargar() -> None:
    row = _row("qwen4-35b-a3b-gsq-rco-q3kxl--rustingstrata")
    installer = FakeBackendInstaller(installed=set())
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["completed"])
    runner = _runner(installer, mm, downloads)

    runner.start(row)
    run = await runner.wait(row.id)

    assert run.status == "done", run.error
    # Primero el llama.cpp Vulkan (trae el RADV que usa RustingStrata), luego él.
    assert installer.calls == [("llamacpp_mks", "vulkan"), ("rustingstrata", None)]
    assert _status(run)["backend:llamacpp_mks"] == "done"
    assert downloads.enqueued[0]["companion_files"] == ["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]


async def test_flavor_auto_deja_elegir_al_instalador() -> None:
    row = _row("gemma-4-e4b-it-qat-ud-q4kxl--llamacpp")
    installer = FakeBackendInstaller(installed=set())
    mm = FakeModelManager()
    runner = _runner(installer, mm, FakeDownloads(mm, ["completed"]))
    runner.start(row)
    run = await runner.wait(row.id)
    assert run.status == "done"
    assert installer.calls == [("llamacpp_mks", None)]


async def test_fallo_a_medias_y_reintento_sin_repetir_lo_hecho() -> None:
    row = _row("qwen4-35b-a3b-gsq-rco-q3kxl--llamacpp-vulkan")
    installer = FakeBackendInstaller(installed=set())
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["failed", "completed"])
    runner = _runner(installer, mm, downloads)

    runner.start(row)
    run = await runner.wait(row.id)
    assert run.status == "failed"
    assert _status(run) == {
        "backend:llamacpp_mks": "done",
        "download": "failed",
        "register": "pending",
    }
    assert "Connection reset" in run.error and "Reintentar" in run.error
    assert installer.calls == [("llamacpp_mks", "vulkan")]

    runner.start(row)
    retry = await runner.wait(row.id)
    assert retry.status == "done", retry.error
    # El backend ya estaba: no se vuelve a instalar; la descarga se reencola.
    assert installer.calls == [("llamacpp_mks", "vulkan")]
    assert _status(retry)["backend:llamacpp_mks"] == "skipped"
    assert len(downloads.enqueued) == 2
    assert retry.model_id in mm.registered


async def test_fallo_del_backend_para_la_cadena_y_el_reintento_lo_vuelve_a_intentar() -> None:
    row = _row("qwen3.6-35b-a3b-ud-q4km--llamacpp-cuda")
    installer = FakeBackendInstaller(installed=set(), fail={"llamacpp_mks"})
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["completed"])
    runner = _runner(installer, mm, downloads)

    runner.start(row)
    run = await runner.wait(row.id)
    assert run.status == "failed"
    assert "no hay imagen publicada" in run.error
    assert downloads.enqueued == []  # no se descarga para un backend que no está

    installer.fail.clear()
    runner.start(row)
    retry = await runner.wait(row.id)
    assert retry.status == "done", retry.error
    assert installer.calls == [("llamacpp_mks", "cuda"), ("llamacpp_mks", "cuda")]


async def test_reintento_con_el_modelo_ya_dado_de_alta_no_descarga() -> None:
    row = _row("gemma-4-e4b-it-qat-ud-q4kxl--llamacpp")
    installer = FakeBackendInstaller(installed={"llamacpp_mks"})
    mm = FakeModelManager(registered={recs.row_model_id(row)})
    downloads = FakeDownloads(mm, [])
    runner = _runner(installer, mm, downloads)
    runner.start(row)
    run = await runner.wait(row.id)
    assert run.status == "done"
    assert downloads.enqueued == []
    assert _status(run) == {
        "backend:llamacpp_mks": "skipped",
        "download": "skipped",
        "register": "skipped",
    }


async def test_sigue_una_descarga_que_ya_estaba_en_marcha() -> None:
    row = _row("qwen3.6-35b-a3b-ud-q4km--rustingstrata")
    installer = FakeBackendInstaller(installed={"rustingstrata"})
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["completed"])
    await downloads.enqueue(
        source="huggingface",
        model_ref=row.model.repo,
        artifact=row.model.artifact,
        companion_files=None,
        register_config={
            "default_backend": "rustingstrata",
            "model_key": row.model.model_key,
        },
    )
    runner = _runner(installer, mm, downloads)
    runner.start(row)
    run = await runner.wait(row.id)
    assert run.status == "done"
    assert len(downloads.enqueued) == 1
    assert run.download.job_id == "job1"


async def test_mientras_corre_devuelve_la_misma_ejecucion() -> None:
    row = _row("gemma-4-e4b-it-qat-ud-q4kxl--llamacpp")
    installer = FakeBackendInstaller(installed={"llamacpp_mks"})
    mm = FakeModelManager()
    runner = _runner(installer, mm, FakeDownloads(mm, ["completed"]))
    first = runner.start(row)
    assert runner.start(row) is first
    await runner.wait(row.id)
    assert runner.list_runs()[0].status == "done"


async def test_tag_de_ollama_se_baja_de_la_biblioteca_para_llamacpp() -> None:
    """gemma4:26b: el mismo tag (y blobs) que sirve el hub, servido por llama.cpp."""
    row = _row("gemma4-26b--llamacpp-cuda")
    installer = FakeBackendInstaller(installed=set())
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["completed"])
    runner = _runner(installer, mm, downloads)

    runner.start(row)
    run = await runner.wait(row.id)

    assert run.status == "done", run.error
    assert installer.calls == [("llamacpp_mks", "cuda")]
    sent = downloads.enqueued[0]
    assert sent["source"] == "ollama"
    assert sent["model_ref"] == "gemma4:26b"
    assert sent["artifact"] is None and sent["companion_files"] is None
    assert sent["register_config"]["default_backend"] == "llamacpp_mks"
    assert run.model_id == "llamacpp_mks/gemma4:26b"
    assert "biblioteca de Ollama" in run.steps[1].label


async def test_sigue_una_descarga_de_ollama_en_marcha() -> None:
    row = _row("ornith-1.5-35b--llamacpp-cuda")
    installer = FakeBackendInstaller(installed={"llamacpp_mks"})
    mm = FakeModelManager()
    downloads = FakeDownloads(mm, ["completed"])
    await downloads.enqueue(
        source="ollama",
        model_ref="ornith-1.5:35b",
        artifact=None,
        companion_files=None,
        register_config={"default_backend": "llamacpp_mks", "model_key": "ornith-1.5:35b"},
    )
    runner = _runner(installer, mm, downloads)
    runner.start(row)
    run = await runner.wait(row.id)
    assert run.status == "done"
    assert len(downloads.enqueued) == 1
