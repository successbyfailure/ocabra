"""Biblioteca de música de espera y mezcla con las frases (0.202)."""

from __future__ import annotations

import asyncio
import io
import math
import shutil
import struct
import wave
from array import array

import pytest

from ocabra.config import settings
from ocabra.core import realtime_music as library
from ocabra.core import realtime_waiting_mix as wm
from tests.test_realtime_cold_start_streaming import _sent, _thinking_session


def _tone(n: int, amp: int = 8000) -> bytes:
    return array("h", (int(amp * math.sin(i / 7)) for i in range(n))).tobytes()


def _peak(pcm: bytes) -> int:
    a = array("h")
    a.frombytes(pcm)
    return max(abs(x) for x in a) if a else 0


def test_mix_never_wraps_around_and_ducker_moves_at_its_pace():
    loud = array("h", [30000] * 100).tobytes()
    assert _peak(wm.mix(loud, loud)) == 32767
    ducker = wm.Ducker(-14.0)
    music = array("h", [10000] * 6000).tobytes()  # 0.25 s at 24 kHz
    ducker.apply(music, True, 0.25)
    assert ducker.level == pytest.approx(wm.db_to_gain(-14.0))  # down within 0.15 s
    ducker.apply(music, False, 0.25)
    assert ducker.level < 1.0  # up takes 0.4 s: not there after one chunk
    ducker.apply(music, False, 0.25)
    assert ducker.level == 1.0
    assert wm.parse_duck("pause") is None
    assert wm.parse_duck(5) == 0.0 and wm.parse_duck("x") == -14.0
    assert wm.parse_gain_db(-100) == -30.0


@pytest.mark.asyncio
async def test_tracks_start_with_a_fade_in_and_chain_one_after_another():
    pcm = wm.faded_track(_tone(2400), 8000)
    first = array("h")
    first.frombytes(pcm[:20])
    assert first[0] == 0  # fade-in from silence
    served = []

    async def nxt():
        served.append(1)
        return pcm

    bed = wm.TrackBed(nxt)
    out = await bed.next(len(pcm) * 2 + 10)
    assert len(out) == len(pcm) * 2 + 10 and len(served) == 3


@pytest.fixture
def lib(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "realtime_music_dir", str(tmp_path / "music"))
    library.clear_cache()
    yield tmp_path / "music"
    library.clear_cache()


def _stereo_wav(seconds: float = 1.0, rate: int = 44100, amp: int = 20000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        frames = b"".join(
            struct.pack("<hh", int(amp * math.sin(i / 9)), int(amp * math.sin(i / 9)))
            for i in range(int(rate * seconds))
        )
        w.writeframes(frames)
    return buf.getvalue()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
@pytest.mark.asyncio
async def test_an_upload_is_stored_mono_24k_at_the_music_level(lib):
    track = await library.import_track("Ascensor 1", _stereo_wav(), "ascensor.wav")
    assert track["name"] == "Ascensor 1" and 0.9 <= track["seconds"] <= 1.1
    with wave.open(str(lib / "Ascensor 1.wav"), "rb") as w:
        assert (w.getnchannels(), w.getframerate()) == (1, 24000)
        pcm = w.readframes(w.getnframes())
    assert library._rms(pcm) == pytest.approx(library._target_rms(), rel=0.1)
    assert library.track_pcm("Ascensor 1", 8000)  # resampled for a G.711 session
    library.rename_track("Ascensor 1", "Ascensor")
    assert [t["name"] for t in library.list_tracks()] == ["Ascensor"]
    library.delete_track("Ascensor")
    assert library.list_tracks() == []


@pytest.mark.asyncio
async def test_bad_names_and_formats_are_refused(lib):
    for bad in ("../x", ".oculto", "a/b", ""):
        with pytest.raises(library.MusicLibraryError):
            library.clean_name(bad)
    with pytest.raises(library.MusicLibraryError):
        await library.import_track("ok", b"data", "virus.exe")


@pytest.mark.asyncio
async def test_shuffle_plays_every_track_before_repeating(monkeypatch):
    session = _thinking_session("on")
    names = ["a", "b", "c"]
    monkeypatch.setattr(library, "track_names", lambda: list(names))
    played = []

    async def track(name):
        played.append(name)
        return b"\x01\x00" * 10

    session._library_track = track  # noqa: SLF001
    for _ in range(6):
        await session._next_shuffled_track()  # noqa: SLF001
    assert sorted(played[:3]) == names and sorted(played[3:]) == names
    assert played[2] != played[3]  # no back-to-back repeat across rounds


def _counting_bed(session):
    calls = []

    class Bed:
        async def next(self, n, stage=None):
            calls.append(n)
            return _tone(n // 2, 6000)

    async def make(sound):
        return Bed()

    session._waiting_bed = make  # noqa: SLF001
    return calls


async def _phrase_then_answer(session):
    session.thinking_phrases = ["Déjame pensar…"]
    session._filler_audio = _async(_tone(24000 * 1, 9000))  # noqa: SLF001 - 1 s phrase

    async def thinker(messages, **kwargs):
        for _ in range(30):
            await asyncio.sleep(0.1)
            yield {"type": "reasoning"}
        yield {"type": "content", "text": "Hola."}
        yield {"type": "finish", "reason": "stop"}

    session._stream_llm = thinker  # noqa: SLF001
    await asyncio.wait_for(session._run_pipeline(), timeout=8)  # noqa: SLF001


def _async(value):
    async def f(*a, **k):
        return value

    return f


@pytest.mark.asyncio
async def test_the_music_keeps_playing_lower_under_the_phrase():
    session = _thinking_session("on")
    session.thinking_sound = "music"
    session.thinking_duck_db = -14.0
    calls = _counting_bed(session)
    await _phrase_then_answer(session)
    sent_s = sum(
        len(__import__("base64").b64decode(e["delta"])) / 2 / session.output_audio_rate
        for e in _sent(session)
        if e.get("filler")
    )
    # the bed was read for every chunk, the phrase included: one stream
    assert len(calls) * 0.25 == pytest.approx(sent_s, abs=0.3)


@pytest.mark.asyncio
async def test_pause_stops_the_music_while_the_phrase_plays():
    session = _thinking_session("on")
    session.thinking_sound = "music"
    session.thinking_duck_db = None  # "pause"
    calls = _counting_bed(session)
    await _phrase_then_answer(session)
    sent_s = sum(
        len(__import__("base64").b64decode(e["delta"])) / 2 / session.output_audio_rate
        for e in _sent(session)
        if e.get("filler")
    )
    assert len(calls) * 0.25 <= sent_s - 0.9  # ~1 s of phrase without music


@pytest.mark.asyncio
async def test_a_missing_library_track_falls_back_to_the_synthetic_music(lib):
    session = _thinking_session("on")
    bed = await session._waiting_bed("file:no-existe")  # noqa: SLF001
    assert isinstance(bed._primary, wm.LoopBed)  # noqa: SLF001
    assert await bed.next(480)
    shuffled = await session._waiting_bed("shuffle")  # noqa: SLF001 - empty library
    assert isinstance(shuffled._primary, wm.LoopBed)  # noqa: SLF001


def test_thinking_sound_accepts_library_values():
    from ocabra.core.realtime_session import _thinking_sound

    assert _thinking_sound("file:Ascensor 1") == "file:Ascensor 1"
    assert _thinking_sound("SHUFFLE") == "shuffle"
    assert _thinking_sound("file:") == "none"
    assert _thinking_sound("otra") == "none"


def _mono_wav(path, seconds: float = 0.5, amp: int = 8000, rate: int = 24000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(_tone(int(rate * seconds), amp))


def test_track_cache_follows_the_files_on_disk(lib):
    """Asked before it exists, replaced or deleted by hand: never stale."""
    assert library.track_pcm("radio", 24000) is None
    _mono_wav(lib / "radio.wav", amp=8000)
    first = library.track_pcm("radio", 24000)
    assert first and library.track_pcm("radio", 24000) is first  # cached
    _mono_wav(lib / "radio.wav", seconds=0.7, amp=4000)
    second = library.track_pcm("radio", 24000)
    assert second and len(second) != len(first)
    (lib / "radio.wav").unlink()
    assert library.track_pcm("radio", 24000) is None
    (lib / "roto.wav").write_bytes(b"no es un wav")
    assert library.track_pcm("roto", 24000) is None


@pytest.mark.asyncio
async def test_a_track_gone_mid_wait_switches_to_the_synthetic_music():
    served = [_tone(240)]

    async def nxt():
        return served.pop() if served else None

    async def music():
        return _tone(480, amp=3000)

    bed = wm.TrackBed(nxt, music)
    out = await bed.next(2000)
    assert len(out) == 2000 and out[480:] != b"\x00" * (2000 - 480)
    assert _peak(await bed.next(960)) > 0  # still the music, not silence


@pytest.mark.asyncio
async def test_a_failing_bed_never_breaks_the_wait(monkeypatch):
    class Broken:
        async def next(self, n, stage=None):
            raise RuntimeError("disco roto")

    async def music():
        return wm.LoopBed(_tone(480, amp=3000))

    bed = wm.GuardedBed(Broken(), music)
    assert _peak(await bed.next(960)) > 0

    async def no_music():
        raise RuntimeError("tampoco")

    silent = wm.GuardedBed(Broken(), no_music)
    assert await silent.next(100) == b"\x00" * 100

    session = _thinking_session("on")

    async def boom(sound):
        raise OSError("biblioteca ilegible")

    monkeypatch.setattr(session, "_build_waiting_bed", boom)
    fallback = await session._waiting_bed("file:radio")  # noqa: SLF001
    assert isinstance(fallback._primary, wm.LoopBed)  # noqa: SLF001
