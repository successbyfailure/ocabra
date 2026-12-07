"""
oCabra Chatterbox TTS Worker — ResembleAI Chatterbox Multilingual

Standalone FastAPI worker that loads a Chatterbox model and exposes
the standard oCabra TTS worker interface:

  GET  /health           — liveness probe
  GET  /info             — runtime metadata
  GET  /voices           — available voices (minimal: "default" + voice cloning)
  POST /synthesize       — full-text synthesis, returns audio
  POST /synthesize/stream — sentence-by-sentence streaming synthesis
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import io
import logging
import os
import sys
import tempfile
import threading
import wave
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _audio_common import (  # noqa: E402
    FORMAT_CONTENT_TYPES,
    is_cuda_fatal,  # noqa: E402
)
from _audio_common import (
    encode_audio as _encode_audio,
)
from _audio_common import (
    make_streaming_wav_header as _make_streaming_wav_header,
)
from _audio_common import (
    split_sentences as _split_sentences,
)
from _audio_common import (
    wav_params as _wav_params,
)
from _audio_common import (
    wav_to_pcm as _wav_to_pcm,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Idiomas del modelo multilingüe (chatterbox.mtl_tts.SUPPORTED_LANGUAGES, 0.1.7).
# El inglés y el turbo solo hablan inglés.
CHATTERBOX_LANGUAGES = [
    "ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja",
    "ko", "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh",
]  # fmt: skip
# Turbo exige al menos 5 s de referencia (AssertionError si no).
TURBO_MIN_REFERENCE_S = 5.0

# Default sample rate for Chatterbox output
_DEFAULT_SAMPLE_RATE = 24000
# Voces de referencia preparadas que se guardan (LRU).
VOICE_CACHE_SIZE = 64
CUDA_RESTART_RETRY_S = 10


class CudaWorkerPoisoned(RuntimeError):
    """The process CUDA context is unusable and this worker must restart."""


def _install_multilingual_token_guard(module: Any, vocab_size: int) -> None:
    """Drop every acoustic token that the S3Gen embedding cannot represent.

    Chatterbox 0.1.7's multilingual module imports a ``drop_invalid_tokens``
    helper that only trims SOS/EOS. T3 can nevertheless sample other special
    ids above S3Gen's 6561-entry vocabulary; passing one to CUDA poisons the
    whole process with a device-side assert. The sibling S3Gen helper already
    applies this exact bounds filter, so install it at the module seam before
    loading the model.
    """
    original = module.drop_invalid_tokens
    if getattr(original, "_ocabra_bounds_checked", False):
        return

    def bounded(tokens: Any) -> Any:
        cleaned = original(tokens)
        valid = (cleaned >= 0) & (cleaned < vocab_size)
        invalid_count = int((~valid).sum().item())
        if invalid_count:
            logging.getLogger(__name__).warning(
                "chatterbox_invalid_speech_tokens_dropped count=%d vocab_size=%d",
                invalid_count,
                vocab_size,
            )
            cleaned = cleaned[valid]
        size = cleaned.numel() if hasattr(cleaned, "numel") else cleaned.size
        if int(size) == 0:
            raise RuntimeError("Chatterbox generated no valid speech tokens")
        return cleaned

    bounded._ocabra_bounds_checked = True  # type: ignore[attr-defined]
    module.drop_invalid_tokens = bounded


class VoiceCache:
    """LRU de lo que el modelo prepara de una voz de referencia.

    Clave: huella SHA-256 del audio (más lo que cambie el resultado). Valor: el
    objeto que devuelve la preparación (``Conditionals`` en Chatterbox).
    """

    def __init__(self, max_entries: int = VOICE_CACHE_SIZE) -> None:
        self.max_entries = max_entries
        self._items: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Any) -> Any:
        with self._lock:
            value = self._items.get(key)
            if value is None:
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self.hits,
                "misses": self.misses,
                "size": len(self._items),
                "max_size": self.max_entries,
            }


# ---------------------------------------------------------------------------
# Runtime state
# ---------------------------------------------------------------------------


class ChatterboxRuntime:
    def __init__(self) -> None:
        self.model_id: str = ""
        self.gpu_indices: list[int] = []
        self.device: str = "cpu"
        self.model: Any = None
        self.sample_rate: int = _DEFAULT_SAMPLE_RATE
        self.is_turbo: bool = False
        self.error: str | None = None
        # Voz que trae el modelo al cargarse; se repone en las peticiones sin
        # referencia (antes heredaban la última voz clonada).
        self.default_conds: Any = None
        self.voice_cache = VoiceCache()
        # ``model.conds`` es estado compartido del modelo: fijarlo y generar
        # tiene que ir junto (las síntesis corren en hilos con to_thread).
        self.generate_lock = threading.Lock()


runtime = ChatterboxRuntime()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------


def _resolve_model_path(model_id: str) -> str:
    """Resolve model_id to a local path or HF repo ID."""
    models_dir = os.environ.get("MODELS_DIR", "")
    hf_id = model_id
    for prefix in ("chatterbox/", "tts/"):
        if hf_id.startswith(prefix):
            hf_id = hf_id[len(prefix) :]
            break
    if models_dir:
        local = os.path.join(models_dir, "huggingface", hf_id.replace("/", "--"))
        if os.path.isdir(local):
            return local
    return hf_id


def _is_turbo(model_id: str) -> bool:
    return "turbo" in model_id.lower()


def _is_multilingual(model_id: str) -> bool:
    """El modelo multilingüe (23 idiomas) vive en el mismo repo que el inglés;
    se elige por el id del modelo de oCabra (``…multilingual…`` o ``…mtl…``)."""
    lowered = model_id.lower()
    return "multilingual" in lowered or "mtl" in lowered


# Nombres que manda el cliente (o Qwen3-TTS) → código que espera Chatterbox.
_LANGUAGE_NAMES = {
    "english": "en", "spanish": "es", "french": "fr", "german": "de", "italian": "it",
    "portuguese": "pt", "russian": "ru", "chinese": "zh", "japanese": "ja", "korean": "ko",
    "arabic": "ar", "dutch": "nl", "polish": "pl", "turkish": "tr", "hindi": "hi",
}  # fmt: skip


def _language_code(language: str | None) -> str:
    value = (language or "").strip().lower()
    if not value or value == "auto":
        return "en"
    return _LANGUAGE_NAMES.get(value, value.split("-")[0].split("_")[0])


def _patch_perth_watermarker() -> None:
    """Replace missing PerthImplicitWatermarker with DummyWatermarker.

    The perth C++ extension often fails to compile, leaving
    PerthImplicitWatermarker as None.  Chatterbox's __init__ then crashes
    with ``TypeError: 'NoneType' object is not callable``.  Patching the
    module before import lets the model load without watermarking.
    """
    import perth

    if perth.PerthImplicitWatermarker is None:
        perth.PerthImplicitWatermarker = perth.DummyWatermarker
        logging.getLogger(__name__).warning(
            "perth_implicit_watermarker_unavailable, using DummyWatermarker"
        )


def _load_chatterbox(model_id: str, device: str) -> tuple[Any, int, bool]:
    """Load Chatterbox model. Returns (model, sample_rate, is_turbo)."""
    import torch  # noqa: F401 — ensure torch is available

    _patch_perth_watermarker()

    is_turbo = _is_turbo(model_id)

    if _is_multilingual(model_id):
        import chatterbox.mtl_tts as multilingual  # type: ignore[import]
        from chatterbox.models.s3tokenizer import SPEECH_VOCAB_SIZE  # type: ignore[import]

        _install_multilingual_token_guard(multilingual, SPEECH_VOCAB_SIZE)

        model = multilingual.ChatterboxMultilingualTTS.from_pretrained(device=device)
    elif is_turbo:
        from chatterbox.tts_turbo import ChatterboxTurboTTS  # type: ignore[import]

        model = ChatterboxTurboTTS.from_pretrained(device=device)
    else:
        from chatterbox.tts import ChatterboxTTS  # type: ignore[import]

        model = ChatterboxTTS.from_pretrained(device=device)

    # Chatterbox outputs at 24000 Hz; use model attribute if available
    sample_rate = getattr(model, "sr", _DEFAULT_SAMPLE_RATE)
    return model, sample_rate, is_turbo


# ---------------------------------------------------------------------------
# Audio helpers
# ---------------------------------------------------------------------------


def _numpy_to_wav(audio: Any, sample_rate: int) -> bytes:
    import numpy as np

    audio_np = np.asarray(audio, dtype=np.float32)
    if audio_np.ndim > 1:
        audio_np = audio_np.squeeze()
    max_abs = float(np.max(np.abs(audio_np)))
    if max_abs > 0:
        audio_np = audio_np / max_abs
    pcm = (audio_np * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _tensor_to_wav(audio_tensor: Any, sample_rate: int) -> bytes:
    """Convert a torch.Tensor to WAV bytes."""
    import torch

    if isinstance(audio_tensor, torch.Tensor):
        audio_np = audio_tensor.cpu().numpy()
    else:
        audio_np = audio_tensor
    return _numpy_to_wav(audio_np, sample_rate)


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------


def _load_voice_ref(voice_ref: str) -> Any:
    """Load a voice reference audio file for voice cloning.

    Accepts a file path. Returns the loaded audio tensor suitable
    for passing to Chatterbox's generate method.
    """
    import torchaudio  # type: ignore[import]

    wav, sr = torchaudio.load(voice_ref)
    return wav, sr


def _decode_reference_audio(base64_audio: str) -> str:
    """Decode base64-encoded audio to a temporary WAV file. Returns file path."""
    import base64
    import tempfile

    data = base64.b64decode(base64_audio)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp.write(data)
    tmp.close()
    return tmp.name


_ALLOWED_VOICE_REF_DIRS = (
    "/data/profiles/",
    "/data/models/",
    "/tmp/",
)


def _is_voice_ref_path_safe(path: str) -> bool:
    """Check that a voice_ref path is within an allowed oCabra-controlled directory.

    Prevents path traversal attacks by resolving the real path and checking
    it starts with one of the allowed prefixes.
    """
    if not path:
        return False
    try:
        resolved = os.path.realpath(path)
    except (OSError, ValueError):
        return False
    return any(resolved.startswith(prefix) for prefix in _ALLOWED_VOICE_REF_DIRS)


def _resolve_voice_ref(voice_ref: str | None, reference_audio: str | None) -> str | None:
    """Resolve voice reference from either a file path or base64 audio.

    Only paths within oCabra-controlled directories are accepted.
    Returns a file path (possibly temporary) or None.
    """
    if voice_ref:
        if not _is_voice_ref_path_safe(voice_ref):
            logging.getLogger(__name__).warning(
                "voice_ref path rejected (outside allowed dirs): %s", voice_ref
            )
            return None
        if os.path.isfile(voice_ref):
            return voice_ref
    if reference_audio:
        return _decode_reference_audio(reference_audio)
    return None


def _repeat_to_min_duration(path: str, min_seconds: float) -> str:
    """Si la referencia dura menos de *min_seconds*, la repite hasta pasarlos.

    Devuelve la misma ruta si ya es bastante larga, o un WAV temporal (que el
    llamante borra). Turbo rechaza referencias de menos de 5 s y muchas
    grabaciones de voz son más cortas; repetirla conserva el timbre.
    """
    import numpy as np
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if len(audio) == 0 or len(audio) / sample_rate >= min_seconds:
        return path
    copies = int(np.ceil(min_seconds * 1.05 * sample_rate / len(audio)))
    gap = np.zeros(int(0.15 * sample_rate), dtype=np.float32)
    tiled = np.concatenate([np.concatenate([audio, gap]) for _ in range(copies)])
    fd, out = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    sf.write(out, tiled, sample_rate)
    return out


def _reference_bytes(
    voice_ref: str | None, reference_audio: str | None
) -> tuple[bytes, str | None] | None:
    """Bytes del audio de referencia y, si viene de un fichero permitido, su ruta.

    Mismas reglas que ``_resolve_voice_ref``: una ruta fuera de los directorios
    permitidos o inexistente cae a ``reference_audio``.
    """
    if voice_ref and _is_voice_ref_path_safe(voice_ref) and os.path.isfile(voice_ref):
        with open(voice_ref, "rb") as fh:
            return fh.read(), voice_ref
    if voice_ref and not _is_voice_ref_path_safe(voice_ref):
        logging.getLogger(__name__).warning(
            "voice_ref path rejected (outside allowed dirs): %s", voice_ref
        )
    if reference_audio:
        return base64.b64decode(reference_audio), None
    return None


def _voice_cache_key(rt: ChatterboxRuntime, audio: bytes) -> tuple[str, str]:
    """Huella de la voz. La exageración no entra: ``generate`` rehace
    ``conds.t3.emotion_adv`` cuando no coincide con la pedida (y Turbo la ignora),
    así que lo preparado vale para cualquier exageración."""
    return rt.model_id, hashlib.sha256(audio).hexdigest()


def _synthesize(
    rt: ChatterboxRuntime,
    text: str,
    voice_ref: str | None = None,
    reference_audio: str | None = None,
    exaggeration: float | None = None,
    cfg_weight: float | None = None,
    temperature: float | None = None,
    language: str | None = None,
) -> bytes:
    """Synthesize text using the loaded Chatterbox model.

    Con voz de referencia, lo que se prepara de ella (``Conditionals``) se guarda
    por huella del audio: las siguientes peticiones con la misma voz se saltan
    la preparación (~5 s por clip en una 3060).
    """
    import torch

    kwargs: dict[str, Any] = {
        "text": text,
    }
    # Antes se aceptaban y no llegaban al modelo. El turbo solo usa la
    # temperatura (exaggeration/cfg_weight los ignora con un aviso en el log).
    controls = (("temperature", temperature),)
    if not rt.is_turbo:
        controls += (("exaggeration", exaggeration), ("cfg_weight", cfg_weight))
    for key, value in controls:
        if value is not None:
            kwargs[key] = float(value)
    if _is_multilingual(rt.model_id):
        kwargs["language_id"] = _language_code(language)

    reference = _reference_bytes(voice_ref, reference_audio)
    cache_key = _voice_cache_key(rt, reference[0]) if reference else None
    cached = rt.voice_cache.get(cache_key) if cache_key else None

    tmp_files: list[str] = []
    try:
        if reference and cached is None:
            # Voice cloning via reference audio (file path or base64)
            audio, ref_path = reference
            if ref_path is None:
                fd, ref_path = tempfile.mkstemp(suffix=".wav")
                with os.fdopen(fd, "wb") as fh:
                    fh.write(audio)
                tmp_files.append(ref_path)
            if rt.is_turbo:
                padded = _repeat_to_min_duration(ref_path, TURBO_MIN_REFERENCE_S)
                if padded != ref_path:
                    tmp_files.append(padded)
                    ref_path = padded
            kwargs["audio_prompt_path"] = ref_path

        with rt.generate_lock:
            if cached is not None:
                rt.model.conds = cached
            elif not reference and rt.default_conds is not None:
                rt.model.conds = rt.default_conds
            try:
                with torch.inference_mode():
                    wav = rt.model.generate(**kwargs)
            except Exception as exc:
                if is_cuda_fatal(exc):
                    # GPU inservible: darse de baja para que oCabra reinicie el
                    # worker (/health pasa a 503) en vez de fallar todo lo demás.
                    rt.error = f"GPU en mal estado, hay que reiniciar el worker: {exc}"[:500]
                    rt.model = None
                    raise CudaWorkerPoisoned(rt.error) from exc
                raise
            if cache_key and cached is None:
                rt.voice_cache.put(cache_key, rt.model.conds)
        return _tensor_to_wav(wav, rt.sample_rate)
    finally:
        for path in tmp_files:
            try:
                os.unlink(path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------


class SynthesizeRequest(BaseModel):
    text: str | None = None
    input: str | None = None  # OpenAI-compat alias for text
    voice: str = "default"
    language: str = "en"
    speed: float = 1.0
    response_format: str = "mp3"
    voice_ref: str | None = None  # path to reference audio for voice cloning
    reference_audio: str | None = None  # base64-encoded reference audio (OpenAI-compat)
    reference_text: str | None = None  # transcript of reference audio (unused but accepted)
    exaggeration: float | None = None
    cfg_weight: float | None = None
    temperature: float | None = None

    @property
    def resolved_text(self) -> str:
        """Return text content, preferring 'input' (OpenAI) over 'text'."""
        return (self.input or self.text or "").strip()


def create_app(model_id: str, gpu_indices: list[int]) -> FastAPI:
    runtime.model_id = model_id
    runtime.gpu_indices = gpu_indices

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        import logging

        log = logging.getLogger("chatterbox_worker")

        use_cuda = os.getenv("CUDA_VISIBLE_DEVICES") not in {None, "", "-1"}
        runtime.device = "cuda" if use_cuda else "cpu"

        try:
            log.info("Loading Chatterbox model '%s' on %s...", model_id, runtime.device)
            model, sample_rate, is_turbo = await asyncio.to_thread(
                _load_chatterbox, model_id, runtime.device
            )
            runtime.model = model
            runtime.sample_rate = sample_rate
            runtime.is_turbo = is_turbo
            runtime.default_conds = getattr(model, "conds", None)
            runtime.error = None
            log.info(
                "Chatterbox model loaded: %s (turbo=%s, sr=%d)",
                model_id,
                is_turbo,
                sample_rate,
            )
        except ImportError as exc:
            runtime.error = (
                f"Chatterbox dependencies not installed: {exc}. "
                "Install with: pip install chatterbox-tts"
            )
            log.error(runtime.error)
        except Exception as exc:
            runtime.error = str(exc)
            log.error("Failed to load Chatterbox model '%s': %s", model_id, exc)

        yield

        runtime.model = None

    app = FastAPI(title="oCabra Chatterbox TTS Worker", lifespan=lifespan)

    def _is_loaded() -> bool:
        return runtime.model is not None

    def _restart_required() -> HTTPException:
        return HTTPException(
            status_code=503,
            detail=runtime.error or "Model not loaded",
            headers={"Retry-After": str(CUDA_RESTART_RETRY_S)},
        )

    @app.get("/health")
    async def health() -> JSONResponse:
        if not _is_loaded():
            raise _restart_required()
        return JSONResponse({"status": "ok", "model_loaded": True, "is_turbo": runtime.is_turbo})

    @app.get("/info")
    async def info() -> JSONResponse:
        return JSONResponse(
            {
                "backend": "chatterbox",
                "model_id": runtime.model_id,
                "gpu_indices": runtime.gpu_indices,
                "device": runtime.device,
                "loaded": _is_loaded(),
                "is_turbo": runtime.is_turbo,
                "sample_rate": runtime.sample_rate,
                "voice_cache": runtime.voice_cache.stats(),
                "error": runtime.error,
            }
        )

    @app.get("/voices")
    async def voices() -> JSONResponse:
        return JSONResponse(
            {
                "voices": ["default"],
                "model_type": "chatterbox",
                "speakers": [],
                "languages": list(CHATTERBOX_LANGUAGES)
                if _is_multilingual(runtime.model_id)
                else ["en"],
                "supports_voice_clone": True,
                # ``SynthesizeRequest.voice`` is never read by this worker
                # (see ``synthesize``/``_synthesize`` below) — OpenAI voice
                # names (alloy, echo...) have no effect, every request gets
                # the single "default" voice or the configured voice clone.
                "openai_voice_map": None,
            }
        )

    @app.post("/synthesize")
    async def synthesize(body: SynthesizeRequest) -> StreamingResponse:
        if not body.resolved_text:
            raise HTTPException(status_code=400, detail="'text' is required")
        if not _is_loaded():
            raise _restart_required()

        fmt = body.response_format.lower()

        try:
            wav_bytes = await asyncio.to_thread(
                _synthesize,
                runtime,
                body.resolved_text,
                body.voice_ref,
                body.reference_audio,
                body.exaggeration,
                body.cfg_weight,
                body.temperature,
                body.language,
            )
        except CudaWorkerPoisoned as exc:
            raise HTTPException(
                status_code=503,
                detail=str(exc),
                headers={"Retry-After": str(CUDA_RESTART_RETRY_S)},
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        encoded, content_type = _encode_audio(wav_bytes, fmt)

        return StreamingResponse(
            io.BytesIO(encoded),
            media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="speech.{fmt}"'},
        )

    @app.post("/synthesize/stream")
    async def synthesize_stream(body: SynthesizeRequest) -> StreamingResponse:
        if not body.resolved_text:
            raise HTTPException(status_code=400, detail="'text' is required")
        if not _is_loaded():
            raise _restart_required()

        fmt = body.response_format.lower()
        sentences = _split_sentences(body.resolved_text)
        content_type = FORMAT_CONTENT_TYPES.get(fmt, "audio/mpeg")

        async def _generate():
            # Both ``_wav_to_pcm`` (numpy copy) and ``_encode_audio`` (ffmpeg
            # subprocess for mp3/opus/aac/flac fallbacks) are blocking. Running
            # them on the asyncio loop thread stalls Starlette's chunked
            # response writer between sentences, which collapses the whole
            # stream into a single late burst at the end — observed TTFB equal
            # to total duration before this fix. Offload to a worker thread so
            # the loop can push the previous chunk to the client while the
            # next encode runs.
            wav_header_sent = False
            for sentence in sentences:
                wav_bytes = await asyncio.to_thread(
                    _synthesize,
                    runtime,
                    sentence,
                    body.voice_ref,
                    body.reference_audio,
                    body.exaggeration,
                    body.cfg_weight,
                    body.temperature,
                    body.language,
                )
                if not wav_bytes:
                    continue

                if fmt == "wav":
                    if not wav_header_sent:
                        sr, ch, bits = _wav_params(wav_bytes)
                        yield _make_streaming_wav_header(sr, ch, bits)
                        wav_header_sent = True
                    yield await asyncio.to_thread(_wav_to_pcm, wav_bytes)
                elif fmt == "pcm":
                    yield await asyncio.to_thread(_wav_to_pcm, wav_bytes)
                else:
                    encoded, _ = await asyncio.to_thread(_encode_audio, wav_bytes, fmt)
                    yield encoded

        return StreamingResponse(
            _generate(),
            media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="speech.{fmt}"'},
        )

    return app


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="oCabra Chatterbox TTS worker")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu-indices", default="")
    args = parser.parse_args()

    gpu_indices = [int(i) for i in args.gpu_indices.split(",") if i.strip()]
    app = create_app(args.model_id, gpu_indices)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
