"""Bounds on the per-part multipart upload caps (deuda-codigo#17).

Both caps are validated like any other bounded setting in config.py: a value
out of range in .env makes ``Settings()`` raise, so the api refuses to start
instead of serving with a cap of 0 MB or a runaway one.
"""

import pytest
from pydantic import ValidationError

from ocabra.api.internal.config import ServerConfigPatch
from ocabra.config import (
    OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT,
    OPENAI_IMAGE_MAX_PART_SIZE_MB_LIMIT,
    Settings,
)

_CASES = [
    (
        "OPENAI_AUDIO_MAX_PART_SIZE_MB",
        "openai_audio_max_part_size_mb",
        256,
        OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT,
    ),
    (
        "OPENAI_IMAGE_MAX_PART_SIZE_MB",
        "openai_image_max_part_size_mb",
        25,
        OPENAI_IMAGE_MAX_PART_SIZE_MB_LIMIT,
    ),
]


@pytest.mark.parametrize(("env", "field", "default", "limit"), _CASES)
def test_default_is_inside_the_range(monkeypatch, env, field, default, limit):
    monkeypatch.delenv(env, raising=False)
    value = getattr(Settings(_env_file=None), field)
    assert value == default
    assert 1 <= value <= limit


@pytest.mark.parametrize(("env", "field", "default", "limit"), _CASES)
def test_accepts_the_limit(monkeypatch, env, field, default, limit):
    monkeypatch.setenv(env, str(limit))
    assert getattr(Settings(_env_file=None), field) == limit


@pytest.mark.parametrize(("env", "field", "default", "limit"), _CASES)
@pytest.mark.parametrize("bad", ["0", "-5", "100000"])
def test_rejects_zero_negative_and_runaway(monkeypatch, env, field, default, limit, bad):
    monkeypatch.setenv(env, bad)
    with pytest.raises(ValidationError) as exc:
        Settings(_env_file=None)
    assert field in str(exc.value)


def test_panel_patch_uses_the_same_audio_bounds():
    ok = ServerConfigPatch.model_validate(
        {"openaiAudioMaxPartSizeMb": OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT}
    )
    assert ok.openai_audio_max_part_size_mb == OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT
    for bad in (0, OPENAI_AUDIO_MAX_PART_SIZE_MB_LIMIT + 1, 100_000):
        with pytest.raises(ValidationError):
            ServerConfigPatch.model_validate({"openaiAudioMaxPartSizeMb": bad})
