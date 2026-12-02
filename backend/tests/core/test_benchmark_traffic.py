"""El tráfico de usuarios solo interrumpe una prueba de calidad si compite."""

from types import SimpleNamespace

import pytest

from ocabra.benchmarks.catalog import is_performance_suite
from ocabra.benchmarks.manager import benchmark_model_ids, competes_with_benchmark, model_gpus


class FakeModels:
    def __init__(self, states, requests=()):
        self.states = states
        self.requests = list(requests)

    async def get_state(self, model_id):
        return self.states.get(model_id)

    def active_requests_snapshot(self):
        return self.requests


def state(status="loaded", gpus=()):
    return SimpleNamespace(status=SimpleNamespace(value=status), current_gpu=list(gpus))


def req(model_id):
    return {"requestId": model_id, "model": model_id, "modelId": model_id}


def test_performance_suites_are_the_speed_ones():
    assert is_performance_suite("ocabra", "velocidad")
    assert is_performance_suite("ocabra", "rapida")
    assert not is_performance_suite("ocabra", "fuentes")
    assert not is_performance_suite("fulcrum", "criba")
    assert not is_performance_suite("ifeval", "full")


@pytest.mark.asyncio
async def test_traffic_competes_only_for_the_measured_resources():
    models = FakeModels(
        {
            "llamacpp_mks/gemma4:26b": state(gpus=[1]),
            "llamacpp_mks/inkling::0123456789ab": state(gpus=[1]),
            "whisper/large-v3": state(gpus=[0]),
            "llamacpp_mks/qwen3-embedding:0.6b-cpu": state(gpus=[]),
            "llamacpp_mks/ornith": state(status="configured"),
        }
    )
    bench = {"llamacpp_mks/inkling::0123456789ab"}
    gpus = await model_gpus(models, bench)
    assert gpus == {1}
    # Mismo modelo (otro worker del mismo despliegue) y misma GPU: compiten.
    assert await competes_with_benchmark(models, req("llamacpp_mks/inkling"), bench, gpus)
    assert await competes_with_benchmark(models, req("llamacpp_mks/gemma4:26b"), bench, gpus)
    # Sin cargar: cargarlo puede desalojar al medido.
    assert await competes_with_benchmark(models, req("llamacpp_mks/ornith"), bench, gpus)
    assert await competes_with_benchmark(models, req("desconocido"), bench, gpus)
    # Otra GPU o CPU: no le quita nada a la medida de calidad.
    assert not await competes_with_benchmark(models, req("whisper/large-v3"), bench, gpus)
    assert not await competes_with_benchmark(
        models, req("llamacpp_mks/qwen3-embedding:0.6b-cpu"), bench, gpus
    )
    # Si no se sabe en qué GPU mide el benchmark, cualquier GPU compite.
    assert await competes_with_benchmark(models, req("whisper/large-v3"), set(), set())


def test_benchmark_model_ids_are_its_own_requests():
    identity = SimpleNamespace(user_id="bench")
    models = FakeModels(
        {},
        [
            SimpleNamespace(user_id="bench", model_id="a::0123456789ab"),
            SimpleNamespace(user_id="otro", model_id="b"),
        ],
    )
    assert benchmark_model_ids(models, identity) == {"a::0123456789ab"}
