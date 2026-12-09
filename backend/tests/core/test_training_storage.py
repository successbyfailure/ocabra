"""Espacio en disco de Entrenamiento (core/training_storage.py)."""

from __future__ import annotations

from ocabra.core import training_storage as ts


def test_mide_cada_parte_y_nombra_trabajos(tmp_path):
    job = tmp_path / "wakeword" / "jobs" / "11111111-aaaa"
    job.mkdir(parents=True)
    (job / "features.bin").write_bytes(b"x" * 3000)
    (tmp_path / "wakeword" / "samples" / "s1").mkdir(parents=True)
    (tmp_path / "wakeword" / "samples" / "s1" / "a.wav").write_bytes(b"x" * 500)
    (tmp_path / "datasets" / "d1").mkdir(parents=True)
    (tmp_path / "datasets" / "d1" / "data.jsonl").write_bytes(b"x" * 200)
    out = ts.measure(tmp_path, {"11111111-aaaa": "«Oye Pepe»", "s1": "Familia"})
    assert out["disk"]["total"] > 0 and out["disk"]["free"] >= 0
    groups = {g["id"]: g for g in out["groups"]}
    ww = {i["id"]: i for i in groups["wakeword"]["items"]}
    assert ww["jobs"]["bytes"] == 3000
    assert ww["jobs"]["children"] == [{"label": "«Oye Pepe»", "bytes": 3000}]
    assert ww["samples"]["children"] == [{"label": "Familia", "bytes": 500}]
    assert groups["wakeword"]["bytes"] == 3500
    assert groups["lora"]["bytes"] == 200
    # Carpetas que no existen: cero, sin fallar
    assert {i["id"]: i["bytes"] for i in groups["lora"]["items"]}["inputs"] == 0
