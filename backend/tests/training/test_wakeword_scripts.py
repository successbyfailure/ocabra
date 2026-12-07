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
    assert len(list((tmp_path / "samples" / "holdout").glob("usr-*.wav"))) == 3
    assert len(list((tmp_path / "samples" / "seen").glob("usr-*.wav"))) == 7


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
    rng = random.Random(0)
    qwen = wv.engine_payload("qwen3-tts-1.7b-base", "oye cabra", "es", rng)
    assert qwen["language"] == "Spanish"
    assert 48 <= qwen["max_new_tokens"] <= 120
    assert "exaggeration" not in qwen
    cb = wv.engine_payload("chatterbox-multilingual", "oye cabra", "es", rng)
    assert {"exaggeration", "cfg_weight", "temperature"} <= cb.keys()
    assert "max_new_tokens" not in cb


def test_reusing_samples_replaces_old_user_takes(tmp_path):
    samples = tmp_path / "samples"
    for split in ("seen", "holdout"):
        (samples / split).mkdir(parents=True)
        (samples / split / "usr-old-t1_0000.wav").write_bytes(b"RIFF")
        (samples / split / "piper_00000.wav").write_bytes(b"RIFF")
    assert wt.reset_user_samples(samples) == 2
    assert not list(samples.glob("*/usr-*.wav"))
    assert len(list(samples.glob("*/piper_*.wav"))) == 2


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
