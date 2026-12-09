"""Adaptar el reparto multi-GPU automático a la VRAM libre al cargar.

Un preset de llama.cpp en dos tarjetas lleva un ``tensor_split`` calculado al
dar de alta el modelo (``auto_setup``, ``placement.auto``). Si después algo que
oCabra no gestiona ocupa una de las tarjetas (un escritorio remoto, otro
proceso), su parte deja de caber aunque en la otra sobre sitio, y cada carga
fallaba con «GPU 0 shard: need 10156 MB, only 9660 MB available after
eviction» (qwen4, 2026-12-09: ~40 fallos en 3 horas).

:func:`rebalanced_shards` mueve lo que no cabe a las demás tarjetas y
:func:`rebalanced_ratios` traduce el reparto nuevo a ``tensor_split``. Solo se
usa con repartos automáticos: uno puesto a mano no se toca.
"""

from __future__ import annotations

import math

#: Margen que se deja libre en la tarjeta que se queda corta.
MARGIN_MB = 256
MARGIN_PCT = 0.03
#: Por debajo de esta fracción de lo que pedía, no compensa repartir: la
#: tarjeta casi no tiene sitio y el modelo quedaría desequilibrado.
MIN_KEEP_FRACTION = 0.25
#: Un reparto adaptado se reutiliza en las cargas siguientes durante este
#: tiempo: encontrar otra vez la tarjeta corta cuesta ~24 s de espera.
REMEMBER_S = 3600.0


def rebalanced_shards(
    required: dict[int, int], short_available: dict[int, int]
) -> dict[int, int] | None:
    """New per-GPU requirement moving what the short cards cannot hold to
    the others (in proportion to what each one already takes), or None if
    it cannot be done (every card short, or one left with almost nothing)."""
    others = [gpu for gpu in required if gpu not in short_available]
    if not others or not short_available:
        return None
    new = dict(required)
    moved = 0
    for gpu, available in short_available.items():
        need = required.get(gpu, 0)
        target = int(available - max(MARGIN_MB, need * MARGIN_PCT))
        if target < need * MIN_KEEP_FRACTION:
            return None
        if target >= need:
            continue
        moved += need - target
        new[gpu] = target
    base = sum(required[gpu] for gpu in others) or 1
    for gpu in others:
        new[gpu] = required[gpu] + math.ceil(moved * required[gpu] / base)
    return new


def rebalanced_ratios(
    order: list[int],
    ratios: list[float],
    required: dict[int, int],
    new_required: dict[int, int],
) -> list[float]:
    """``tensor_split`` for ``new_required``, in ``order``.

    Each card holds a fixed part (compute buffers, output layer) that does
    not follow the ratio, so scaling the ratio by the same factor as the
    memory falls short where it shrinks: the shrinking cards get the factor
    to the power 1.5 (measured on qwen4: ratio 32 % → 10.0 GB, 24 % → 7.9 GB).
    """
    out: list[float] = []
    for gpu, ratio in zip(order, ratios, strict=True):
        old = max(1, required.get(gpu, 1))
        factor = new_required.get(gpu, old) / old
        if factor < 1:
            factor = factor**1.5
        out.append(max(0.0, ratio) * factor)
    total = sum(out) or 1.0
    return [round(value / total * 100.0, 3) for value in out]
