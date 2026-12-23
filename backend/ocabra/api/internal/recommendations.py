"""«Get models» recommendations: model + backend pairs for this server's hardware.

See ``core/model_recommendations.py`` (the table and the matching) and
``core/recommendation_installer.py`` (the one-click chain). Everything here
asks for ``model_manager``, the role that downloading models and installing
backends already require.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from ocabra.api._deps_auth import UserContext, require_role
from ocabra.core import model_recommendations as recs
from ocabra.core.recommendation_installer import RecommendationInstaller
from ocabra.schemas.recommendations import InstallRunOut, RecommendationsResponse

router = APIRouter(tags=["recommendations"])


def _installer(request: Request) -> RecommendationInstaller:
    """The app's chain runner, created on first use."""
    state = request.app.state
    runner = getattr(state, "recommendation_installer", None)
    if runner is None:
        from ocabra.api.internal.downloads import download_manager

        runner = RecommendationInstaller(
            state, getattr(state, "backend_installer", None), download_manager
        )
        state.recommendation_installer = runner
    return runner


async def _registered(request: Request) -> set[str]:
    mm = getattr(request.app.state, "model_manager", None)
    if mm is None:
        return set()
    try:
        return {str(s.model_id) for s in await mm.list_states()}
    except Exception:  # noqa: BLE001 — the list is a hint, not required
        return set()


async def _evaluate(request: Request) -> tuple[Any, RecommendationsResponse]:
    table = recs.load_table()
    hardware = await recs.read_hardware(request.app.state)
    installed = recs.installed_backends_detail(
        getattr(request.app.state, "backend_installer", None)
    )
    fits, excluded = recs.recommend(table, hardware, installed, await _registered(request))
    return table, RecommendationsResponse(
        reviewed=table.reviewed,
        hardware=hardware.out(),
        recommendations=fits,
        excluded=excluded,
    )


@router.get(
    "/recommendations",
    response_model=RecommendationsResponse,
    summary="Model + backend pairs recommended for this server",
)
async def list_recommendations(
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> RecommendationsResponse:
    """Cross the hand-kept recommendation table with this server's hardware.

    Requires ``model_manager`` (the role that downloads models and installs
    backends).

    Returns:
        ``reviewed`` (date the table was last checked), ``hardware`` (vendor,
        per-GPU budget for one model, RAM, CPU cores, free disk),
        ``recommendations`` (pairs that fit, fastest measured first, each with
        ``reason``, ``warnings``, the backends it needs and whether they are
        installed, and ``expected``: the measured figure with the machine it
        comes from and ``otherHardware`` when that is another kind of card;
        ``null`` = not measured) and ``excluded`` (pairs that do not fit, with
        the reason).
    """
    _table, response = await _evaluate(request)
    return response


@router.get(
    "/recommendations/installs",
    response_model=list[InstallRunOut],
    summary="Progress of recommendation installs",
)
async def list_recommendation_installs(
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> list[InstallRunOut]:
    """Install chains started from «Get models» since the api started.

    Requires ``model_manager``.

    Returns:
        One run per recommendation (the latest), newest first: ``status``
        (``running``, ``done``, ``failed``), its ``steps`` (backends, download,
        registration) with progress and errors, the download job's progress
        and the warnings of the automatic configuration.
    """
    return _installer(request).list_runs()


@router.post(
    "/recommendations/{recommendation_id}/install",
    response_model=InstallRunOut,
    summary="Install a recommended model + backend pair",
    responses={
        404: {"description": "Unknown recommendation"},
        409: {"description": "The pair does not fit this server"},
    },
)
async def install_recommendation(
    recommendation_id: str,
    request: Request,
    _user: UserContext = Depends(require_role("model_manager")),
) -> InstallRunOut:
    """Install the backend(s) if missing, download the model and register it.

    Requires ``model_manager``. Returns at once; follow the run with
    ``GET /ocabra/recommendations/installs``. Calling it again after a failure
    retries: installed backends, a download in progress and a registered
    model are not redone. While a run is going, returns that run.

    Args:
        recommendation_id: ``id`` of a row of ``GET /ocabra/recommendations``.

    Returns:
        The run (``InstallRunOut``).

    Raises:
        HTTPException 404: no such recommendation.
        HTTPException 409: it does not fit this server (``detail`` says why).
    """
    table, evaluation = await _evaluate(request)
    row = next((r for r in table.recommendations if r.id == recommendation_id), None)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Unknown recommendation '{recommendation_id}'")
    blocked = next((r for r in evaluation.excluded if r.id == recommendation_id), None)
    if blocked is not None:
        raise HTTPException(status_code=409, detail=blocked.reason)
    return _installer(request).start(row)
