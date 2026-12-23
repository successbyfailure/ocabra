"""A preset's measured context, and when it still describes the load.

The context probe (a real load grown to the limit) and the automatic setup
(``llama-fit-params`` projections) record in ``runtime_policy.context_probe``
the context that fits a preset. The load path re-plans every use case with the
theoretical formula (``vram_capacity.resolve_use_case``), which did not know
about either: gemma4 E4B, probed at 131072 on a 6 GB 3060, was cut to 15572 on
every load (backends#58, 2026-12-22).

A measurement is only valid for the configuration it was taken with: the
GPUs, the slots, the KV type and the placement (layers or experts in RAM,
split). :func:`measurement_config` is that fingerprint; it is stored with the
record and compared before the measurement is trusted. A record without one
(taken before this existed) is not trusted at load: the formula keeps
protecting it until the preset is probed again.
"""

from __future__ import annotations

from typing import Any

from ocabra.core.vram_planner import normalize_cache_type_alias

#: Placement keys that only describe how the preset was made, not the load.
_PLACEMENT_IGNORED = {"auto"}
_KV_LABELS = {"q8_0": "q8", "q4_0": "q4", "f16": "fp16"}


def measurement_config(
    *,
    gpu_indices: Any,
    parallelism: Any,
    kv_cache_dtype: Any,
    placement: Any,
) -> dict[str, Any]:
    """Fingerprint of what a capacity measurement depends on."""
    try:
        gpus = sorted({int(g) for g in (gpu_indices or ())})
    except (TypeError, ValueError):
        gpus = []
    try:
        slots = max(1, int(parallelism or 1))
    except (TypeError, ValueError):
        slots = 1
    kv = normalize_cache_type_alias(kv_cache_dtype or "fp16")
    kv = _KV_LABELS.get(kv, kv)
    place = (
        {
            str(k): v
            for k, v in (placement or {}).items()
            if v is not None and str(k) not in _PLACEMENT_IGNORED
        }
        if isinstance(placement, dict)
        else {}
    )
    return {"gpu_indices": gpus, "parallelism": slots, "kv_cache_dtype": kv, "placement": place}


def preset_measurement_config(preset: Any, gpu_indices: Any) -> dict[str, Any]:
    """:func:`measurement_config` of a persisted runtime preset on ``gpu_indices``."""
    from ocabra.core.runtime_preset_capacity import preset_placement

    return measurement_config(
        gpu_indices=gpu_indices,
        parallelism=getattr(preset, "parallelism", 1),
        kv_cache_dtype=getattr(preset, "kv_cache_dtype", None),
        placement=preset_placement(preset),
    )


def trusted_measured_context(policy: Any, preset: Any, gpu_indices: Any) -> int | None:
    """Context measured (probe) or projected (llama-fit) for exactly this preset.

    ``None`` unless the preset has a fixed context equal to the recorded one and
    the record's configuration matches the preset's current one on
    ``gpu_indices``. Same units as ``preset.context_tokens`` (aggregate pool for
    unified-KV presets, per slot otherwise).
    """
    probes = policy.get("context_probe") if isinstance(policy, dict) else None
    probe = probes.get(getattr(preset, "preset_key", None)) if isinstance(probes, dict) else None
    if not isinstance(probe, dict) or not isinstance(probe.get("config"), dict):
        return None
    try:
        measured = int(probe.get("context_tokens") or 0)
        configured = int(getattr(preset, "context_tokens", 0) or 0)
    except (TypeError, ValueError):
        return None
    if measured <= 0 or getattr(preset, "context_mode", None) != "fixed" or configured != measured:
        return None
    if probe["config"] != preset_measurement_config(preset, gpu_indices):
        return None
    return measured
