"""¿Compite una petición por los recursos de un modelo? (benchmarks y clase «de fondo»).

Lo usan dos sitios que tienen que ceder ante el tráfico de usuarios:

* el runner de benchmarks (``ocabra.benchmarks.manager``), que pausa una prueba
  de calidad cuando una petición ajena compite con el modelo medido;
* la clase de petición «de fondo» (``ocabra.core.background_requests``), que no
  empieza mientras haya tráfico interactivo en su modelo o en su GPU.

La regla es la misma en los dos casos y por eso vive aquí.
"""

from __future__ import annotations

from typing import Any


async def model_gpus(model_manager: Any, model_ids: set[str]) -> set[int]:
    """GPUs en las que están cargados ahora ``model_ids`` (vacío si ninguno)."""
    gpus: set[int] = set()
    for model_id in model_ids:
        state = await model_manager.get_state(model_id)
        if state is not None:
            gpus.update(state.current_gpu or ())
    return gpus


async def competes_for_resources(
    model_manager: Any,
    request: dict[str, object],
    own_models: set[str],
    own_gpus: set[int],
) -> bool:
    """Si la petición ``request`` compite por los recursos de ``own_models``.

    Compite si va al mismo modelo (comparando el despliegue, sin el sufijo de
    runtime del worker), si su modelo comparte GPU con ``own_gpus`` o si no
    está cargado (cargarlo puede desalojar a los nuestros). Un modelo ya
    cargado en otra GPU o en CPU no quita nada. Con ``own_gpus`` vacío toda
    petición a un modelo cargado en GPU cuenta como competidora.

    Args:
        model_manager: El ``ModelManager`` (solo se usa ``get_state``).
        request: ``{"modelId"|"model": <worker key o id>}`` de la petición ajena.
        own_models: Worker keys propios.
        own_gpus: GPUs que ocupan (o van a ocupar) los modelos propios.

    Returns:
        ``True`` si compite.
    """
    from ocabra.core.model_ids import strip_worker_suffix

    model_id = str(request.get("modelId") or request.get("model") or "")
    base = strip_worker_suffix(model_id)
    if any(strip_worker_suffix(own) == base for own in own_models):
        return True
    state = await model_manager.get_state(model_id)
    if state is None and base != model_id:
        state = await model_manager.get_state(base)
    if state is None:
        return True
    if getattr(state.status, "value", state.status) != "loaded":
        return True
    gpus = set(state.current_gpu or ())
    if not gpus:
        return False  # en CPU
    return not own_gpus or bool(gpus & own_gpus)
