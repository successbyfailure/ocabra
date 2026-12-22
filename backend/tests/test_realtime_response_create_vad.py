"""``response.create`` y el buffer de audio según ``turn_detection`` (0.218.2).

Con ``server_vad`` el buffer lo confirma el VAD al detectar el fin de la voz;
``response.create`` no debe confirmarlo también. Hasta 0.218.2 lo hacía: tras
cada ``function_call_output`` + ``response.create`` se lanzaba un STT de más,
y el ruido/silencio que quedaba en el buffer tras el VAD acababa como un turno
de usuario alucinado por Whisper. Con ``turn_detection: null`` (turnos
manuales) se mantiene el comportamiento anterior.
"""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from tests.test_realtime_cold_start_streaming import _sent, _session

_NOISE = b"\x10\x00\xf0\xff" * 4000  # ~0.5 s de PCM16 16 kHz


def _tool_round_trip_session(turn_detection):
    session = _session()
    session._llm_ready.set()  # noqa: SLF001
    session._should_use_native_audio = AsyncMock(return_value=False)  # noqa: SLF001
    transcribed: list[int] = []

    async def transcribe(pcm):
        transcribed.append(len(pcm))
        return "gracias por ver el vídeo"

    session._transcribe = transcribe  # noqa: SLF001
    session._generate_response = AsyncMock()  # noqa: SLF001
    session.vad_enabled = turn_detection == "server_vad"
    # The previous response ended with a function call.
    session.conversation.append(
        {
            "id": "item_call",
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"},
                }
            ],
        }
    )
    # Noise left in the buffer after the VAD's speech_stopped.
    session.audio_buffer.extend(_NOISE)
    return session, transcribed


async def _send_tool_result_and_create(session) -> None:
    await session._handle_conversation_item_create(  # noqa: SLF001
        {
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": "call_1", "output": "12:00"},
        }
    )
    await session._handle_response_create({"type": "response.create"})  # noqa: SLF001


@pytest.mark.asyncio
async def test_server_vad_response_create_after_a_tool_does_not_commit_the_buffer():
    session, transcribed = _tool_round_trip_session("server_vad")

    await _send_tool_result_and_create(session)

    types = [e["type"] for e in _sent(session)]
    assert "input_audio_buffer.committed" not in types
    assert transcribed == []
    # No hallucinated user turn after the tool result.
    assert [m["role"] for m in session.conversation] == ["assistant", "tool"]
    # The audio stays for the VAD's next commit.
    assert bytes(session.audio_buffer) == _NOISE
    session._generate_response.assert_awaited_once()  # noqa: SLF001


@pytest.mark.asyncio
async def test_manual_turns_still_commit_the_buffer_on_response_create():
    session, transcribed = _tool_round_trip_session(None)

    await _send_tool_result_and_create(session)

    types = [e["type"] for e in _sent(session)]
    assert "input_audio_buffer.committed" in types
    assert transcribed == [len(_NOISE)]
    assert not session.audio_buffer
    session._generate_response.assert_awaited_once()  # noqa: SLF001
