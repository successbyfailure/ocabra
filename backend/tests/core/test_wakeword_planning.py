"""Palabras de activación, segunda tanda: tiempos, estimación, casi palabras,
reutilizar muestras, umbral servido, paquete para pods e inferencia."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from ocabra.core import wakeword_planning as wp

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "wakeword"


# ── tiempos por etapa ──


def test_tiempos_por_etapa_se_acumulan_y_la_fallida_no_cuenta():
    job = SimpleNamespace(progress=None, report=None)
    wp.track_stage(job, {"event": "phase", "phase": "assets"}, 100.0)
    wp.track_stage(job, {"event": "progress", "stage": "assets"}, 105.0)  # no cambia nada
    wp.track_stage(job, {"event": "phase", "phase": "generating"}, 160.0)
    wp.track_stage(job, {"event": wp.STAGE_END, "ok": True}, 760.0)
    assert job.report["stage_seconds"] == {"assets": 60.0, "generating": 600.0}
    assert "stage_current" not in job.progress
    # La ejecución de entrenar repite assets (rápido) y suma.
    wp.track_stage(job, {"event": "phase", "phase": "assets"}, 1000.0)
    wp.track_stage(job, {"event": "phase", "phase": "features"}, 1002.0)
    wp.track_stage(job, {"event": "phase", "phase": "training"}, 1100.0)
    wp.track_stage(job, {"event": wp.STAGE_END, "ok": False}, 1500.0)
    seconds = job.report["stage_seconds"]
    assert seconds["assets"] == 62.0 and seconds["features"] == 98.0
    assert "training" not in seconds  # quedó a medias


# ── estimación ──

CONFIG = {
    "sources": {
        "piper": {"enabled": True, "count": 3000},
        "libritts": {"enabled": True, "count": 3000},
        "clones": {
            "enabled": True,
            "engines": ["qwen3-tts-1.7b-base", "chatterbox-multilingual"],
            "corpora": ["mls"],
            "per_speaker": 20,
            "holdout_share": 0.15,
        },
    },
    "negatives": {"adversarial_per_speaker": 6, "speech_language": True},
    "stt_filter": True,
    "train": {"preset": "normal"},
}


def test_cantidades_de_trabajo():
    work = wp.work_amounts(CONFIG)
    # Piper 3000 + prueba min(400, 3000//7=428) + casi palabras min(1500, 1500)
    assert work["piper"] == 3000 + 400 + 1500
    assert work["steps"] == 25000
    # mls: 40 locutores, 6 de prueba; 34*20 + 6*5 clones, la mitad por motor,
    # y las casi palabras (34*6) solo con el primero.
    assert work["clones"]["chatterbox-multilingual"] == pytest.approx(355)
    assert work["clones"]["qwen3-tts-1.7b-base"] == pytest.approx(355 + 204)
    assert work["clones_positive"] == pytest.approx(710)


def test_estimacion_por_defecto_y_medida():
    base = wp.estimate(CONFIG, 0, "NVIDIA GeForce RTX 3060", [])
    stages = {s["stage"]: s for s in base["stages"]}
    assert base["basis"] == "defaults"
    assert [s["stage"] for s in base["stages"]] == list(wp.STAGES)
    assert stages["training"]["seconds"] == round(25000 / 280 * 60)
    assert stages["generating"]["seconds"] == round(4900 / 5 + 3000 / 3)
    assert stages["exporting"]["seconds"] == 120
    assert base["total_seconds"] == sum(s["seconds"] for s in base["stages"])
    on_3090 = wp.estimate(CONFIG, 1, "NVIDIA GeForce RTX 3090", [])
    assert {s["stage"]: s["seconds"] for s in on_3090["stages"]}["training"] == round(
        25000 / 400 * 60
    )

    # Un trabajo anterior en la misma GPU entrenó al doble de lo previsto.
    expected = wp.model_seconds(CONFIG, "NVIDIA GeForce RTX 3060", 0)
    history = [
        {
            "config": CONFIG,
            "gpu": 0,
            "gpu_name": "NVIDIA GeForce RTX 3060",
            "stage_seconds": {"training": expected["training"] * 2},
        }
    ]
    measured = wp.estimate(CONFIG, 0, "NVIDIA GeForce RTX 3060", history)
    by = {s["stage"]: s for s in measured["stages"]}
    assert by["training"]["seconds"] == round(expected["training"] * 2)
    assert by["training"]["basis"] == "measured" and measured["basis"] == "mixed"
    # En otra GPU el ritmo de entrenamiento no se usa.
    other = wp.estimate(CONFIG, 1, "NVIDIA GeForce RTX 3090", history)
    assert {s["stage"]: s["basis"] for s in other["stages"]}["training"] == "defaults"
    # Todas las etapas medidas → measured.
    full = [{**history[0], "stage_seconds": {k: v for k, v in expected.items()}}]
    assert wp.estimate(CONFIG, 0, "RTX 3060", full)["basis"] == "measured"


def test_estimacion_salta_lo_reutilizado_y_no_aprende_de_ello():
    out = wp.estimate(CONFIG, 0, "RTX 3060", [], skip=("generating", "clones", "filtering"))
    by = {s["stage"]: s["seconds"] for s in out["stages"]}
    assert by["generating"] == by["clones"] == by["filtering"] == 0
    history = [
        {
            "config": CONFIG,
            "gpu": 0,
            "stage_seconds": {"generating": 3.0},
            "reuse": {"samples": "full"},
        }
    ]
    assert "generating" not in wp.stage_factors(history, 0)


# ── casi palabras ──


def test_lee_la_respuesta_del_llm_de_varias_formas():
    assert wp.parse_suggestions('{"suggestions": ["oye cobra", "hoy cabra"]}') == [
        "oye cobra",
        "hoy cabra",
    ]
    fenced = '<think>hmm {"x": 1}</think>Aquí van:\n```json\n["oye cobra", "oye cabras"]\n```'
    assert wp.parse_suggestions(fenced) == ["oye cobra", "oye cabras"]
    assert wp.parse_suggestions('{"items": [{"phrase": "olla cabra"}]}') == ["olla cabra"]
    assert wp.parse_suggestions("1. oye cobra\n- «hoy cabra»\nSugerencias:") == [
        "oye cobra",
        "«hoy cabra»",
    ]


def test_filtra_la_frase_variantes_duplicados_y_largas():
    items = [
        "Oye Cabra",  # la propia frase
        "oye, kabra",  # la misma escrita de otra forma
        "oshe cabra",  # variante de pronunciación del usuario
        "Oye cobra",
        "oye cobra.",  # duplicado
        "",
        "esto tiene demasiadas palabras para ser una",
        "«hoy cabra»",
    ]
    out = wp.clean_suggestions(items, "oye cabra", ["oshe cabra"])
    assert out == ["oye cobra", "hoy cabra"]


def test_mensajes_piden_json_en_el_idioma():
    messages = wp.near_miss_messages("oye cabra", "es", ["oshe cabra"])
    assert "español" in messages[1]["content"] and "suggestions" in messages[1]["content"]
    assert "oshe cabra" in messages[1]["content"]


# ── reutilizar muestras ──


def test_plan_de_reutilizacion():
    ww, lang = "oye cabra", "es"
    same = wp.reuse_plan((CONFIG, ww, lang), (dict(CONFIG, train={"steps": 50000}), ww, lang))
    assert same["samples"] == "full"
    more = json.loads(json.dumps(CONFIG))
    more["sources"]["piper"]["count"] = 6000
    assert wp.reuse_plan((CONFIG, ww, lang), (more, ww, lang))["samples"] == "topup"
    assert wp.reuse_plan((more, ww, lang), (CONFIG, ww, lang))["samples"] is None
    other = dict(CONFIG, adversarial_phrases=["hoy cabra"])
    plan = wp.reuse_plan((CONFIG, ww, lang), (other, ww, lang))
    assert plan["samples"] is None and "adversarial_phrases" in plan["reason"]
    assert wp.reuse_plan((CONFIG, ww, lang), (CONFIG, ww, "en"))["samples"] is None
    unfinished = wp.reuse_plan((CONFIG, ww, lang), (CONFIG, ww, lang), parent_generated=False)
    assert unfinished["samples"] == "topup"


# ── umbral servido y pods ──


def test_reescribe_el_manifiesto(tmp_path):
    path = tmp_path / "oye.json"
    path.write_text(
        json.dumps(
            {"model": "oye.tflite", "micro": {"probability_cutoff": 0.98, "sliding_window_size": 5}}
        )
    )
    wp.rewrite_manifest(path, 0.9, None)
    micro = json.loads(path.read_text())["micro"]
    assert micro == {"probability_cutoff": 0.9, "sliding_window_size": 5}
    wp.rewrite_manifest(path, 0.876, 3)
    assert json.loads(path.read_text())["micro"]["probability_cutoff"] == 0.88
    roc = [{"cutoff": 0.85, "frr": 0.1, "faph": 2.0}, {"cutoff": 0.9, "frr": 0.2, "faph": 0.5}]
    entry = wp.served_cutoff_entry(0.89, 3, roc)
    assert entry["expected_faph"] == 0.5 and entry["sliding_window_size"] == 3


def test_paquete_para_pod(tmp_path):
    folder = tmp_path / "job"
    (folder / "samples" / "user" / "s1").mkdir(parents=True)
    (folder / "samples" / "seen").mkdir(parents=True)
    (folder / "samples" / "user" / "s1" / "a.wav").write_bytes(b"RIFF")
    (folder / "samples" / "seen" / "piper_00000.wav").write_bytes(b"RIFF")
    (folder / "wakeword_train.py").write_text("print()")
    (folder / "job.json").write_text('{"id": "j1"}')
    info = wp.write_pod_bundle(folder, tmp_path / "out" / "b.tar.gz")
    with tarfile.open(info["path"]) as archive:
        names = set(archive.getnames())
        meta = json.load(archive.extractfile("bundle.json"))
    assert {"wakeword_train.py", "job.json", "samples/user/s1/a.wav", "bundle.json"} <= names
    assert "samples/seen/piper_00000.wav" not in names  # lo generado no va
    assert meta["job"] == "j1" and meta["cache_requires"]


# ── inferencia ──


def test_inferencia_con_el_modelo_real():
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("pymicro_features")
    from ocabra.core import wakeword_inference as wi

    model = FIXTURES / "oye_cabra.tflite"
    positive = wi.run(model, wi.read_wav_pcm16(FIXTURES / "positive_piper.wav"), 0.98, 5)
    assert positive["max_smoothed"] >= 0.98 and len(positive["detections"]) >= 1
    assert positive["window"] == 5 and positive["probabilities"][0][0] < 0.5
    negative = wi.run(model, wi.read_wav_pcm16(FIXTURES / "near_miss_piper.wav"), 0.98, 5)
    # Sin calentar, el estado a cero daba 0,14 de media aunque fuera silencio.
    assert negative["max_smoothed"] < 0.05 and negative["detections"] == []


def test_detecciones_con_periodo_refractario():
    from ocabra.core.wakeword_inference import detections

    # 2 s de espera tras detectar: una sola palabra no cuenta dos veces (07/12).
    times = [0.0, 0.03, 0.06, 0.5, 1.07, 1.1, 2.1]
    probs = [0.1, 0.99, 0.99, 0.99, 0.99, 0.2, 0.99]
    assert detections(times, probs, 0.98) == [0.03, 2.1]


def test_detector_en_directo_da_lo_mismo_que_la_prueba_completa():
    """Placa en directo: el audio llega en trozos de tamaño cualquiera y la
    media móvil tiene que coincidir con la de ``run`` sobre el clip entero."""
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("pymicro_features")
    import numpy as np

    from ocabra.core import wakeword_inference as wi

    model = FIXTURES / "oye_cabra.tflite"
    pcm = wi.read_wav_pcm16(FIXTURES / "positive_piper.wav")
    pad = np.zeros(wi.PAD_SAMPLES, dtype=np.int16)
    audio = np.concatenate([pad, pcm, pad]).astype(np.int16).tobytes()
    full = wi.run(model, pcm, 0.98, 5)

    live = wi.LiveDetector(model, 0.98, 5)
    scores, found = [], []
    for start in range(0, len(audio), 1234):  # trozos que no casan con 10 ms
        out = live.feed(audio[start : start + 1234])
        scores += out["scores"]
        found += out["detections"]
    expected = [p for _t, p in full["smoothed"]]
    got = [p for _t, p in scores]
    assert len(got) >= len(expected) - 1
    assert got[: len(expected) - 1] == pytest.approx(expected[: len(expected) - 1], abs=1e-3)
    assert bool(found) == bool(full["detections"])
