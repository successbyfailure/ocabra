"""Tests del entrenador de palabras de activación (backend/training/wakeword/).

Solo lo puro: lectura de ``job.json``, fonemas anglicados, umbral, reparto de
locutores y de las grabaciones del usuario, filtro STT y peticiones de TTS.
Lo que necesita TensorFlow, Piper o la API se probó de punta a punta en la
PoC (docs/tasks/wakeword-training-plan.md).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

WAKEWORD_DIR = Path(__file__).resolve().parents[2] / "training" / "wakeword"
sys.path.insert(0, str(WAKEWORD_DIR))

import wakeword_train as wt  # noqa: E402
import wakeword_voices as wv  # noqa: E402


def _job(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "job.json"
    path.write_text(json.dumps(data))
    return path


def test_load_job_maps_the_api_schema(tmp_path):
    job = wt.load_job(
        _job(
            tmp_path,
            {
                "wake_word": "Oye Cabra",
                "language": "es",
                "phrases": ["oye cabra", "oshe cabra"],
                "sources": {
                    "piper": {"enabled": True, "count": 1200, "voices": ["es_ES-davefx-medium"]},
                    "libritts": {"enabled": False},
                    "clones": {
                        "enabled": True,
                        "engines": ["qwen3-tts-1.7b-base"],
                        "corpora": ["mls"],
                    },
                    "user_holdout_share": 0.25,
                },
                "negatives": {
                    "official": False,
                    "speech_language": True,
                    "adversarial_per_speaker": 4,
                },
                "stt_filter": True,
                "train": {"preset": "a_fondo", "adversarial_weight": 10},
                "target_faph": 0.25,
            },
        )
    )
    assert job["piper_samples"] == 1200
    assert job["holdout_samples"] == 171
    assert job["adversarial_samples"] == 600
    assert job["voices"] == ["es_ES-davefx-medium"]
    assert job["generator_samples"] == 0
    assert job["clones"]["engines"] == ["qwen3-tts-1.7b-base"]
    assert job["user_holdout_share"] == 0.25
    assert job["official_negatives"] is False
    assert job["adversarial_per_speaker"] == 4
    assert job["stt_filter"] is True
    assert job["train"]["steps"] == 50000
    assert job["adversarial_weight"] == 10
    assert job["target_faph"] == 0.25


def test_load_job_defaults_and_clones_need_engines(tmp_path):
    job = wt.load_job(
        _job(tmp_path, {"wake_word": "Hola Casa", "sources": {"clones": {"enabled": True}}})
    )
    assert job["phrases"] == ["Hola Casa"]
    assert job["clones"] is None  # activado sin motores = no se clona
    assert job["train"]["steps"] == 10000
    assert job["train"]["negative_class_weight"] == 35


def test_anglicize_reproduces_the_variants_that_worked():
    # 26/30 y 25/30 reconocidas por Whisper en la PoC (06/12).
    assert wt.anglicize("ˈoʝe kˈaβɾa", "A") == "ˈɔɪeɪ kˈæbɹə."
    assert wt.anglicize("ˈoʝe kˈaβɾa", "B") == "ˈoʊjə kˈɑːbɹə."


def test_pick_cutoff_never_returns_the_never_fires_point():
    roc = [
        {"cutoff": 1.0, "frr": 1.0, "faph": 0.0},
        {"cutoff": 0.99, "frr": 0.55, "faph": 0.59},
        {"cutoff": 0.95, "frr": 0.42, "faph": 1.9},
    ]
    # Ninguno cumple 0,5/h: el que menos se dispara, no el 1,00.
    assert wt.pick_cutoff(roc, 0.5)["cutoff"] == 0.99
    assert wt.pick_cutoff(roc, 2.0)["cutoff"] == 0.95


def test_split_speakers_is_by_speaker_and_per_corpus():
    refs = [{"name": f"{c}__{i}", "corpus": c} for c in ("mls", "voxpopuli") for i in range(20)]
    train, holdout = wv.split_speakers(refs, 0.15)
    assert not {r["name"] for r in train} & {r["name"] for r in holdout}
    assert {r["corpus"] for r in holdout} == {"mls", "voxpopuli"}
    assert len(holdout) == 6
    again_train, again_holdout = wv.split_speakers(refs, 0.15)
    assert [r["name"] for r in again_holdout] == [r["name"] for r in holdout]


def test_user_samples_go_to_train_and_holdout(tmp_path):
    folder = tmp_path / "samples" / "user" / "0123456789abcdef"
    folder.mkdir(parents=True)
    for i in range(10):
        (folder / f"toma{i}.wav").write_bytes(b"RIFF" + bytes(2000))
    counts = wv.place_user_samples(tmp_path, 0.3)
    assert counts == {"train": 7, "holdout": 3}
    # Carpetas propias: sus características van aparte de las sintéticas
    assert len(list((tmp_path / "samples" / "user_holdout").glob("usr-*.wav"))) == 3
    assert len(list((tmp_path / "samples" / "user_seen").glob("usr-*.wav"))) == 7
    assert not (tmp_path / "samples" / "seen").exists()


def test_key_words_accept_regional_spellings():
    keys = wv.key_words(["oye cabra", "oye, cabra"])
    assert keys == ["cabra"]
    assert any(k in wv._norm("Oshikabra") for k in keys)
    assert any(k in wv._norm("¡Oye, Cabrá!") for k in keys)
    assert not any(k in wv._norm("Oye, cámara") for k in keys)
    assert not any(k in wv._norm("Oye, cobra") for k in keys)
    glados = wv.key_words(["oye glados"])
    assert glados == ["glados", "glaos"]
    for heard in ("Oye, Glaos.", "Oyeglados", "O sheglados.", "Oye, GLaDOS"):
        assert any(k in wv._norm(heard) for k in glados), heard


def test_engine_payloads_per_engine():
    rng = random.Random(0)
    qwen = wv.engine_payload("qwen3-tts-1.7b-base", "oye cabra", "es", rng)
    assert qwen["language"] == "Spanish"
    assert 48 <= qwen["max_new_tokens"] <= 120
    assert "exaggeration" not in qwen
    cb = wv.engine_payload("chatterbox-multilingual", "oye cabra", "es", rng)
    assert {"exaggeration", "cfg_weight", "temperature"} <= cb.keys()
    assert "max_new_tokens" not in cb


def test_clone_generation_is_single_flight_for_chatterbox(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "ref.wav").write_bytes(b"reference")
    pools: list[int] = []

    class Pool:
        def __init__(self, workers):
            pools.append(workers)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def map(self, fn, items):
            return map(fn, items)

    class Api:
        stage = ""

        def speech(self, _payload):
            return b"RIFF"

    monkeypatch.setattr(wv, "ThreadPoolExecutor", Pool)
    count = wv.generate_clones(
        Api(),
        cache,
        [{"name": "speaker", "path": "ref.wav", "text": "referencia"}],
        ["chatterbox-multilingual", "qwen3-tts-1.7b-base"],
        ["oye pepe"],
        2,
        "es",
        tmp_path / "out",
        "seen-",
        lambda *_args, **_kwargs: None,
        "clones",
    )

    assert count == 2
    assert pools == [1, wv.API_THREADS]


def test_reusing_samples_replaces_old_user_takes(tmp_path):
    samples = tmp_path / "samples"
    for split in ("user_seen", "seen", "holdout"):
        (samples / split).mkdir(parents=True)
        (samples / split / "usr-old-t1_0000.wav").write_bytes(b"RIFF")
        (samples / split / "piper_00000.wav").write_bytes(b"RIFF")
    assert wt.reset_user_samples(samples) == 3
    assert not list(samples.glob("*/usr-*.wav"))
    assert len(list(samples.glob("*/piper_*.wav"))) == 3


def test_stt_filter_skips_what_already_passed(tmp_path):
    folder = tmp_path / "seen"
    folder.mkdir()
    for name in ("piper_00000.wav", "piper_00001.wav", "piper_00002.wav"):
        (folder / name).write_bytes(b"RIFF")
    (folder / ".stt_kept").write_text("piper_00000.wav\n")
    heard: list[str] = []

    class FakeApi:
        def transcribe(self, path, language):
            heard.append(path.name)
            return "oye cabra" if path.name == "piper_00001.wav" else "otra cosa"

    stats = wv.stt_filter(FakeApi(), folder, ["oye cabra"], "es", ("piper_",), lambda *a, **k: None)
    assert sorted(heard) == ["piper_00001.wav", "piper_00002.wav"]
    assert stats == {"piper": {"kept": 1, "rejected": 1}}
    assert (folder / ".stt_kept").read_text().split() == ["piper_00000.wav", "piper_00001.wav"]
    assert (tmp_path / "seen_rechazadas" / "piper_00002.wav").exists()


def test_evaluate_keeps_the_worst_cases_per_source(tmp_path, monkeypatch):
    import wakeword_eval as we

    holdout = tmp_path / "holdout"
    adversarial = tmp_path / "adversarial"
    holdout.mkdir()
    adversarial.mkdir()
    scores = {}
    for i in range(25):
        name = f"hold_{i:03d}.wav"
        (holdout / name).write_bytes(b"")
        scores[name] = i / 25
    for i in range(3):
        name = f"adv_{i}.wav"
        (adversarial / name).write_bytes(b"")
        scores[name] = [0.1, 0.9, 0.5][i]
    monkeypatch.setattr(we, "_fresh_model", lambda tflite: None)
    monkeypatch.setattr(we, "_score", lambda model, path, window: scores[path.name])
    report = we.evaluate(tmp_path / "m.tflite", tmp_path, cutoff=0.5)
    synthetic = report["synthetic_unseen"]["examples"]
    # Positivas: las 20 que menos puntúan, de peor a mejor
    assert len(synthetic) == we.MAX_EXAMPLES
    assert synthetic[0] == {"file": "holdout/hold_000.wav", "score": 0.0}
    assert [e["score"] for e in synthetic] == sorted(e["score"] for e in synthetic)
    # Casi palabras: las que más puntúan primero (las que lo activan)
    near = report["near_misses"]["examples"]
    assert [e["file"] for e in near] == [
        "adversarial/adv_1.wav",
        "adversarial/adv_2.wav",
        "adversarial/adv_0.wav",
    ]
    assert report["near_misses"]["false_accept"] == round(2 / 3, 4)


def _events(capsys) -> list[dict]:
    return [
        json.loads(line[3:])
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("@@ ")
    ]


def test_progress_carries_the_stage_subtask(capsys):
    wt.phase("clones")
    begin = wt.stage_tasks("clones", wt.clone_tasks({"adversarial_per_speaker": 6}, ["cabra"]))
    begin(wt.TASK_CLONES_HOLDOUT)
    wt.emit("progress", stage="clones", done=50, total=120)
    # Otra etapa (o un evento que no es de progreso) no lleva la subtarea
    wt.emit("progress", stage="training", step=10)
    wt.emit("metric", clones={"seen": 1})
    wt.phase("filtering")
    wt.emit("progress", stage="clones", done=1, total=2)
    events = _events(capsys)
    start, progress, training, metric, _phase, after = events[1:]
    assert start == {
        "event": "progress",
        "stage": "clones",
        "done": 0,
        "total": None,
        "task": 2,
        "tasks": 3,
        "task_label": "Clones de prueba",
    }
    assert progress["task"] == 2 and progress["tasks"] == 3 and progress["done"] == 50
    assert "task" not in training and "task" not in metric
    assert "task" not in after  # la fase nueva borra la subtarea


def test_stage_subtasks_follow_the_config():
    job = {"piper_samples": 1000, "holdout_samples": 142, "adversarial_samples": 500}
    assert wt.generating_tasks(job, True, ["cabra"]) == [
        "Voces Piper",
        "LibriTTS",
        "Voces Piper de prueba",
        "Casi palabras",
    ]
    no_piper = {"piper_samples": 0, "holdout_samples": 0, "adversarial_samples": 0}
    assert wt.generating_tasks(no_piper, True, ["cabra"]) == ["LibriTTS"]
    assert wt.generating_tasks(job, False, []) == ["Voces Piper", "Voces Piper de prueba"]
    assert wt.clone_tasks({"adversarial_per_speaker": 0}, ["cabra"]) == [
        "Clones para entrenar",
        "Clones de prueba",
    ]
    assert wt.feature_tasks(False, True, True, False) == ["Casi palabras", "Habla real"]
    # «Mejorar» con tomas nuevas: solo lo vuestro, y al final
    assert wt.feature_tasks(False, False, False, False, True, True) == [
        "Vuestras tomas",
        "Vuestras frases parecidas",
    ]


def test_stt_filter_reanudado_suma_las_cifras_de_antes(tmp_path):
    """08/12: una preparación reanudada solo transcribe lo que faltaba y el
    informe mostraba solo esos clips."""
    folder = tmp_path / "seen"
    folder.mkdir()

    class FakeApi:
        def transcribe(self, path, language):
            return "oye cabra" if "ok" in path.name else "otra cosa"

    for name in ("piper_ok1.wav", "piper_no1.wav"):
        (folder / name).write_bytes(b"RIFF")
    first = wv.stt_filter(FakeApi(), folder, ["oye cabra"], "es", ("piper_",), lambda *a, **k: None)
    assert first == {"piper": {"kept": 1, "rejected": 1}}
    (folder / "piper_ok2.wav").write_bytes(b"RIFF")
    again = wv.stt_filter(FakeApi(), folder, ["oye cabra"], "es", ("piper_",), lambda *a, **k: None)
    assert again == {"piper": {"kept": 2, "rejected": 1}}


def test_las_tomas_propias_se_recortan_al_final_de_la_voz(tmp_path):
    """09/12: una toma de 2,5 s con la palabra al principio dejaba la palabra
    fuera de la ventana que usa microWakeWord (el final del clip)."""
    import wave

    import numpy as np

    rate = 16000
    rng = np.random.default_rng(0)
    silence = (rng.normal(0, 30, int(rate * 0.4))).astype(np.int16)  # ruido de fondo bajo
    voice = (np.sin(np.arange(int(rate * 0.8)) / 8) * 3000).astype(np.int16)
    tail = (rng.normal(0, 30, int(rate * 1.3))).astype(np.int16)
    take = np.concatenate([silence, voice, tail])
    folder = tmp_path / "samples" / "user" / "abcdef1234567890"
    folder.mkdir(parents=True)
    with wave.open(str(folder / "toma.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(take.tobytes())
    wv.place_user_samples(tmp_path, 0.0)
    (out,) = (tmp_path / "samples" / "user_seen").glob("usr-*.wav")
    with wave.open(str(out)) as handle:
        seconds = handle.getnframes() / rate
    # voz (0,8 s) + márgenes (0,2 + 0,15), no los 2,5 s originales
    assert 0.9 < seconds < 1.3


def test_recorte_con_voz_muy_baja_de_una_placa():
    import numpy as np

    rate = 16000
    floor = np.full(rate, 2.0)
    voice = np.sin(np.arange(rate // 2) / 6) * 120  # unos −48 dBFS de pico
    start, end = wv.trim_span(np.concatenate([floor, voice, floor]), rate)
    assert start < rate and abs(start - (rate - 0.2 * rate)) < 400
    assert end <= rate * 2.5 and end > rate * 1.5


def test_frases_parecidas_del_usuario_a_casi_palabras_y_aparte(tmp_path):
    folder = tmp_path / "samples" / "near" / "abcdef1234567890"
    folder.mkdir(parents=True)
    for i in range(10):
        (folder / f"frase{i}.wav").write_bytes(b"RIFF" + bytes(2000))
    stale = tmp_path / "samples" / "adversarial" / "usr-adv-viejo_0000.wav"  # de antes de la 0.191
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"RIFF")
    counts = wv.place_user_near_misses(tmp_path)
    assert counts == {"train": 7, "holdout": 3}
    assert not stale.exists()  # lo de un trabajo anterior se sustituye
    assert len(list((tmp_path / "samples" / "user_adversarial").glob("usr-adv-*.wav"))) == 7
    assert len(list((tmp_path / "samples" / "near_holdout").glob("usr-*.wav"))) == 3
    # Otra vez (idempotente)
    assert wv.place_user_near_misses(tmp_path) == counts


def test_la_evaluacion_mide_aparte_las_frases_parecidas_del_usuario(tmp_path, monkeypatch):
    import wakeword_eval as we

    holdout = tmp_path / "near_holdout"
    holdout.mkdir()
    for i in range(3):
        (holdout / f"usr-x-frase{i}.wav").write_bytes(b"")
    scores = {f"usr-x-frase{i}.wav": s for i, s in enumerate([0.1, 0.99, 0.2])}
    monkeypatch.setattr(we, "_fresh_model", lambda tflite: None)
    monkeypatch.setattr(we, "_score", lambda model, path, window: scores[path.name])
    report = we.evaluate(tmp_path / "m.tflite", tmp_path, cutoff=0.9)
    mine = report["user_near_misses"]
    assert mine["count"] == 3 and mine["false_accept"] == round(1 / 3, 4)
    assert mine["examples"][0]["file"] == "near_holdout/usr-x-frase1.wav"
