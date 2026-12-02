"""Lo que distingue dos medidas del mismo modelo: pesos, reparto real y máquina."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ocabra.benchmarks.model_snapshot import capture, machine_from, placement_from_activity
from ocabra.benchmarks.sampling_override import observed_params
from ocabra.core import model_weights
from tests.core.test_vram_planner import _gguf_bytes


def test_la_cuantizacion_sale_de_la_cabecera_no_del_nombre(tmp_path):
    blob = tmp_path / "sha256-abc"  # un blob de Ollama: el nombre no dice nada
    blob.write_bytes(
        _gguf_bytes(
            {
                "general.architecture": "gemma4",
                "general.file_type": 15,
                "general.size_label": "26B-A4B",
            }
        )
    )
    info = model_weights.describe_file(blob)
    assert info["format"] == "gguf" and info["quantization"] == "Q4_K_M"
    assert info["architecture"] == "gemma4" and info["sizeLabel"] == "26B-A4B"
    assert info["file"] == "sha256-abc" and info["sizeBytes"] == blob.stat().st_size

    assert model_weights.quantization_name(31) == "IQ1_M"
    assert model_weights.quantization_name(39) == "NVFP4"
    assert model_weights.quantization_name(99) == "ftype 99"
    assert model_weights.quantization_name(None) is None

    other = tmp_path / "notes.txt"
    other.write_text("no es un gguf")
    assert "format" not in model_weights.describe_file(other)


@pytest.mark.asyncio
async def test_describe_resuelve_borrador_y_proyector(tmp_path):
    files = {}
    for name, ftype in (("main", 15), ("draft", 7), ("mmproj", 1)):
        path = tmp_path / name
        path.write_bytes(_gguf_bytes({"general.file_type": ftype}))
        files[name] = path

    class Backend:
        def _resolve_model_file(self, model_id, extra):
            return files[{"gemma4:26b": "main", "sha-d": "draft", "sha-m": "mmproj"}[model_id]]

    class Pool:
        async def get_backend(self, backend_type):
            assert backend_type == "llamacpp_mks"
            return Backend()

    extra = {"llama_cpp": {"speculative": {"draft_model_id": "sha-d"}, "mmproj_model_id": "sha-m"}}
    info = await model_weights.describe(Pool(), "llamacpp_mks", "gemma4:26b", extra)
    assert info["quantization"] == "Q4_K_M"
    assert info["draft"]["quantization"] == "Q8_0"
    assert info["mmproj"]["quantization"] == "F16"
    # Backends que no resuelven ficheros (vLLM, whisper…): sin datos, sin fallar.
    assert await model_weights.describe(None, "vllm", "x", {}) == {"format": None}


def test_reparto_real_desde_la_actividad():
    activity = {
        "vramByGpu": {"llamacpp_mks/ornith": {"0": 9000, "1": 14000}},
        "ramByModel": {"llamacpp_mks/ornith": 3652},
        "contexts": {"llamacpp_mks/ornith": {"activePresetKey": "extended", "activeGpus": [0, 1],
                                             "activeMaxTokens": 262144}},
    }  # fmt: skip
    placement = placement_from_activity(activity, "llamacpp_mks/ornith")
    assert placement == {
        "vramByGpuMb": {"0": 9000, "1": 14000},
        "vramTotalMb": 23000,
        "hostRamMb": 3652,
        "activePreset": "extended",
        "activeGpus": [0, 1],
        "contextTokens": 262144,
    }
    assert placement_from_activity(activity, "otro") is None
    assert placement_from_activity(None, "llamacpp_mks/ornith") is None


def test_maquina_con_potencia_y_host():
    hardware = {"available": True, "driverVersion": "615.71.10", "cudaDriverVersion": "13.4",
                "gpus": [{"index": 1, "powerLimitW": 305.0, "powerDefaultLimitW": 370.0}]}  # fmt: skip
    host = {"cpu_model": "Threadripper 3960X", "cpu_count": 48, "cpu_count_physical": 24,
            "mem_total_mb": 96425, "cpu_pct": 20.0, "mem_used_mb": 64000}  # fmt: skip
    machine = machine_from(hardware, host)
    assert machine["driverVersion"] == "615.71.10" and machine["cudaDriverVersion"] == "13.4"
    assert machine["gpus"][0]["powerLimitW"] == 305.0
    # Solo lo que describe la máquina, no la carga del momento.
    assert machine["host"] == {
        "cpuModel": "Threadripper 3960X",
        "cpuThreads": 48,
        "cpuCores": 24,
        "ramTotalMb": 96425,
    }
    assert machine_from({"available": False}, {"error": "x"}) is None


@pytest.mark.asyncio
async def test_la_foto_incluye_pesos_reparto_y_maquina_y_tolera_nodos_viejos():
    base = "llamacpp_mks/gemma4:26b"
    pages = {
        "/ocabra/profiles/gemma4:26b": {"profile_id": "gemma4:26b", "base_model_id": base},
        f"/ocabra/models/{base}": {"model_id": base, "backend_type": "llamacpp_mks"},
        f"/ocabra/models/{base}/weights": {"format": "gguf", "quantization": "Q4_K_M",
                                           "file": "sha256-abc"},
        "/ocabra/models/activity": {"vramByGpu": {base: {"1": 23596}}},
        "/ocabra/gpus/hardware": {"available": True, "driverVersion": "615.71.10", "gpus": []},
        "/ocabra/host/stats": {"cpu_model": "TR", "mem_total_mb": 1024},
    }  # fmt: skip

    async def get_json(path):
        return pages.get(path)

    snap = await capture(get_json, "gemma4:26b")
    assert snap["weights"]["quantization"] == "Q4_K_M"
    assert snap["placement"]["vramByGpuMb"] == {"1": 23596}
    assert snap["machine"]["driverVersion"] == "615.71.10"
    assert snap["machine"]["host"] == {"cpuModel": "TR", "ramTotalMb": 1024}

    # Un nodo con una versión anterior no tiene esos endpoints: la foto sale igual.
    for path in ("/weights", "activity", "hardware", "host/stats"):
        for key in [k for k in pages if k.endswith(path)]:
            del pages[key]
    snap = await capture(get_json, "gemma4:26b")
    assert snap["weights"] is None and snap["placement"] is None and snap["machine"] is None


def test_muestreo_guarda_los_kwargs_de_la_plantilla():
    params = observed_params(
        {
            "temperature": 0.3,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "reasoning_effort": "high",
                "nested": {"no": 1},
            },
        }
    )
    assert params == {
        "temperature": 0.3,
        "enable_thinking": True,
        "chat_template_kwargs.reasoning_effort": "high",
    }


def test_lector_nvml_de_la_maquina(monkeypatch):
    from ocabra.core import gpu_manager as gm

    nvml = SimpleNamespace(
        NVMLError=RuntimeError,
        NVML_CLOCK_SM=1,
        NVML_CLOCK_MEM=2,
        nvmlSystemGetDriverVersion=lambda: "615.71.10",
        nvmlSystemGetCudaDriverVersion_v2=lambda: 13040,
        nvmlDeviceGetCount=lambda: 1,
        nvmlDeviceGetHandleByIndex=lambda i: f"h{i}",
        nvmlDeviceGetName=lambda h: b"NVIDIA GeForce RTX 3090",
        nvmlDeviceGetCudaComputeCapability=lambda h: (8, 6),
        nvmlDeviceGetPowerManagementLimitConstraints=lambda h: (100000, 390000),
        nvmlDeviceGetEnforcedPowerLimit=lambda h: 305000,
        nvmlDeviceGetPowerManagementDefaultLimit=lambda h: 370000,
        nvmlDeviceGetMaxClockInfo=lambda h, kind: {1: 2115, 2: 9751}[kind],
        nvmlDeviceGetMaxPcieLinkGeneration=lambda h: 4,
        nvmlDeviceGetMaxPcieLinkWidth=lambda h: 16,
    )

    def unsupported(h):
        raise RuntimeError("Not Supported")

    nvml.nvmlDeviceGetCurrPcieLinkWidth = unsupported
    monkeypatch.setattr(gm, "pynvml", nvml)
    info = gm._read_hardware_info()
    assert info["driverVersion"] == "615.71.10" and info["cudaDriverVersion"] == "13.4"
    (gpu,) = info["gpus"]
    assert gpu["name"] == "NVIDIA GeForce RTX 3090" and gpu["computeCapability"] == "8.6"
    assert gpu["powerLimitW"] == 305.0 and gpu["powerDefaultLimitW"] == 370.0
    assert gpu["powerMaxLimitW"] == 390.0
    assert gpu["maxSmClockMhz"] == 2115 and gpu["pcieMaxGen"] == 4
    assert gpu["pcieWidth"] is None  # lo que la tarjeta no da queda en None
