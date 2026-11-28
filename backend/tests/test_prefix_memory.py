"""La admisión adaptativa pesa lo que falta por procesar, no el prompt entero."""

from ocabra.core.prefix_memory import PrefixMemory


def _turn(n: int) -> dict:
    messages = [{"role": "system", "content": "eres un agente"}]
    for i in range(n):
        messages.append({"role": "user", "content": f"paso {i}"})
        messages.append({"role": "assistant", "content": f"hecho {i}"})
    messages.append({"role": "user", "content": f"paso {n}"})
    return {"messages": messages}


def test_un_turno_que_sigue_la_conversacion_solo_cuenta_lo_nuevo() -> None:
    """2026-11-28: ornith con ~90 % de cada prompt en caché encolaba con slots
    libres porque cada turno de 95k contaba como 95k de prefill."""
    memory = PrefixMemory()
    first = _turn(0)
    assert memory.uncached_tokens("w", 1, first, 90_000) == 90_000
    # El siguiente turno lleva los mensajes del anterior y añade los suyos.
    second = _turn(0)
    second["messages"] += [
        {"role": "assistant", "content": "hecho 0"},
        {"role": "user", "content": "y ahora"},
    ]
    assert memory.uncached_tokens("w", 1, second, 95_000) == 5_000


def test_otra_conversacion_otro_worker_o_worker_reiniciado_cuentan_entero() -> None:
    memory = PrefixMemory()
    memory.uncached_tokens("w", 1, _turn(1), 90_000)
    longer = _turn(1)
    longer["messages"].append({"role": "assistant", "content": "x"})
    # Otro worker no tiene esa caché.
    assert memory.uncached_tokens("otro", 1, longer, 95_000) == 95_000
    # El mismo worker reiniciado (otro proceso) tampoco.
    assert memory.uncached_tokens("w", 2, longer, 95_000) == 95_000
    # Una conversación distinta no comparte prefijo.
    other = {"messages": [{"role": "user", "content": "otra cosa"}]}
    assert memory.uncached_tokens("w", 2, other, 40_000) == 40_000


def test_caduca_y_sin_mensajes_no_hace_nada() -> None:
    memory = PrefixMemory(ttl_s=0)
    memory.uncached_tokens("w", 1, _turn(0), 90_000)
    longer = _turn(0)
    longer["messages"].append({"role": "assistant", "content": "x"})
    assert memory.uncached_tokens("w", 1, longer, 95_000) == 95_000
    assert memory.uncached_tokens("w", 1, {"prompt": "hola"}, 70_000) == 70_000
