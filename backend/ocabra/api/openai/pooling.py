"""
POST /v1/pooling, /v1/score, /v1/rerank and /v1/classify.
"""

from __future__ import annotations

from typing import Annotated, Any

import httpx
import structlog
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from ocabra.api._deps_auth import UserContext
from ocabra.core.inference.pipeline import RequestDescriptor, RequestOutcome, run_request
from ocabra.core.worker_pool import InferenceTimeoutError, WorkerDegradedError, WorkerGoneError

from ._deps import (
    NON_STREAMING_LOAD_RESPONSE_DOC,
    _openai_error,
    check_capability,
    get_federation_manager,
    get_model_manager,
    get_openai_user,
    get_profile_registry,
    merge_profile_defaults,
    ocabra_response_headers,
    raise_inference_dispatch_error,
    raise_upstream_http_error,
    read_json_object,
    resolve_profile,
    to_backend_body,
)
from ._federation import try_proxy_json
from ._schemas import PoolingRequest, validate_body

router = APIRouter()
logger = structlog.get_logger(__name__)

# REF-01: /v1/pooling declara su flujo y delega en ``run_request`` (fase A).
# Rellena sus dos huecos de la matriz: ``Desconexión`` (cancela el pooling en
# curso si el cliente se va) y la formalización del paso ``admit``, que para
# pooling NO añade reja de reparto justo (conserva su concurrencia alta, igual
# que embeddings; ver ``project_embeddings_inflight_cap``). ``/score``,
# ``/rerank`` y ``/classify`` quedan en ``_resolve_and_forward`` (fase B+).
_POOLING_DESCRIPTOR = RequestDescriptor(
    request_kind="pooling",
    capability="pooling",
    dispatch_path="/pooling",
    federates=True,
    honors_disconnect=True,
    applies_fair_share=False,
)


def _normalize_non_empty_text(value: Any, *, param: str, code: str, message: str) -> str:
    if isinstance(value, str) and value.strip():
        return value
    raise _openai_error(
        message,
        "invalid_request_error",
        param=param,
        code=code,
    )


def _normalize_non_empty_text_list(value: Any, *, param: str, code: str, message: str) -> list[str]:
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, str) and item.strip() for item in value)
    ):
        return value
    raise _openai_error(
        message,
        "invalid_request_error",
        param=param,
        code=code,
    )


def _normalize_classification_input(body: dict[str, Any]) -> dict[str, Any]:
    model_id = str(body.get("model", "")).strip()
    input_value = body.get("input")
    if not model_id:
        raise _openai_error(
            "The 'model' field is required.",
            "invalid_request_error",
            param="model",
            code="missing_model",
        )
    if isinstance(input_value, str):
        if not input_value.strip():
            raise _openai_error(
                "The 'input' field must not be empty.",
                "invalid_request_error",
                param="input",
                code="invalid_input",
            )
        body["model"] = model_id
        body["input"] = input_value
        return body
    if (
        isinstance(input_value, list)
        and input_value
        and all(isinstance(item, str) and item.strip() for item in input_value)
    ):
        body["model"] = model_id
        body["input"] = input_value
        return body
    raise _openai_error(
        "The 'input' field must be a non-empty string or a non-empty list of strings.",
        "invalid_request_error",
        param="input",
        code="invalid_input",
    )


def _normalize_score_request(body: dict[str, Any]) -> dict[str, Any]:
    model_id = str(body.get("model", "")).strip()
    queries = body.get("queries", body.get("query", body.get("text_1")))
    documents = body.get("documents", body.get("document", body.get("text_2")))
    if not model_id:
        raise _openai_error(
            "The 'model' field is required.",
            "invalid_request_error",
            param="model",
            code="missing_model",
        )

    if isinstance(queries, str) and isinstance(documents, str):
        body["model"] = model_id
        body["queries"] = _normalize_non_empty_text(
            queries,
            param="queries",
            code="invalid_queries",
            message="The 'queries' field must be a non-empty string or a non-empty list of strings.",
        )
        body["documents"] = _normalize_non_empty_text(
            documents,
            param="documents",
            code="invalid_documents",
            message="The 'documents' field must be a non-empty string or a non-empty list of strings.",
        )
        body.pop("query", None)
        body.pop("document", None)
        body.pop("text_1", None)
        body.pop("text_2", None)
        return body

    if isinstance(queries, list) and isinstance(documents, list):
        normalized_queries = _normalize_non_empty_text_list(
            queries,
            param="queries",
            code="invalid_queries",
            message="The 'queries' field must be a non-empty string or a non-empty list of strings.",
        )
        normalized_documents = _normalize_non_empty_text_list(
            documents,
            param="documents",
            code="invalid_documents",
            message="The 'documents' field must be a non-empty string or a non-empty list of strings.",
        )
        if len(normalized_queries) != len(normalized_documents):
            raise _openai_error(
                "Batch score requests require 'queries' and 'documents' to have the same length.",
                "invalid_request_error",
                param="documents",
                code="mismatched_batch_length",
            )
        body["model"] = model_id
        body["queries"] = normalized_queries
        body["documents"] = normalized_documents
        body.pop("query", None)
        body.pop("document", None)
        body.pop("text_1", None)
        body.pop("text_2", None)
        return body

    raise _openai_error(
        "Score requests require 'queries' and 'documents' as either strings or lists of equal length.",
        "invalid_request_error",
        param="queries",
        code="invalid_score_shape",
    )


def auto_truncate_pairs(state: Any, forward_path: str, body: dict[str, Any]) -> dict[str, Any]:
    """``/rerank`` and ``/score`` on vLLM: cut each query+document pair to the
    model's context (``truncate_prompt_tokens: -1``, with its own tokenizer)
    instead of answering 400 for one long document — what other rerank APIs
    do (2026-12-10: bge-reranker-v2-m3, «maximum context length is 4096
    tokens»). The client keeps control: an explicit ``truncate_prompt_tokens``
    is left alone, and ``rerank_auto_truncate=false`` turns it off."""
    from ocabra.config import settings

    if (
        forward_path not in ("/rerank", "/score")
        or getattr(state, "backend_type", None) != "vllm"
        or not settings.rerank_auto_truncate
        or "truncate_prompt_tokens" in body
    ):
        return body
    return {**body, "truncate_prompt_tokens": -1}


def _normalize_rerank_documents(documents: list[Any]) -> list[str]:
    normalized: list[str] = []
    for index, item in enumerate(documents):
        if isinstance(item, str) and item.strip():
            normalized.append(item)
            continue
        if isinstance(item, dict):
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                normalized.append(text)
                continue
        raise _openai_error(
            f"Document at index {index} must be a non-empty string or an object with a non-empty 'text' field.",
            "invalid_request_error",
            param="documents",
            code="invalid_documents",
        )
    return normalized


def _normalize_rerank_request(body: dict[str, Any]) -> dict[str, Any]:
    model_id = str(body.get("model", "")).strip()
    query = body.get("query")
    documents = body.get("documents")
    top_n = body.get("top_n")
    if not model_id:
        raise _openai_error(
            "The 'model' field is required.",
            "invalid_request_error",
            param="model",
            code="missing_model",
        )
    if not isinstance(query, str) or not query.strip():
        raise _openai_error(
            "The 'query' field must be a non-empty string.",
            "invalid_request_error",
            param="query",
            code="invalid_query",
        )
    if not isinstance(documents, list) or not documents:
        raise _openai_error(
            "The 'documents' field must be a non-empty list.",
            "invalid_request_error",
            param="documents",
            code="invalid_documents",
        )
    body["model"] = model_id
    body["query"] = query
    body["documents"] = _normalize_rerank_documents(documents)
    if top_n is not None:
        if not isinstance(top_n, int) or top_n < 1:
            raise _openai_error(
                "The 'top_n' field must be a positive integer.",
                "invalid_request_error",
                param="top_n",
                code="invalid_top_n",
            )
        if top_n > len(body["documents"]):
            raise _openai_error(
                "The 'top_n' field must be less than or equal to the number of documents.",
                "invalid_request_error",
                param="top_n",
                code="invalid_top_n",
            )
    return body


async def _resolve_and_forward(
    request: Request,
    body: dict[str, Any],
    capability: str,
    endpoint_label: str,
    forward_path: str,
    user: UserContext,
) -> Any:
    """Shared helper: resolve profile, merge defaults, forward request."""
    model_id: str = body.get("model", "")

    model_manager = get_model_manager(request)
    profile_registry = get_profile_registry(request)

    fed_resp = await try_proxy_json(
        request,
        model_id=model_id,
        body=body,
        federation_manager=get_federation_manager(request),
        model_manager=model_manager,
        profile_registry=profile_registry,
        logger=logger,
    )
    if fed_resp is not None:
        return fed_resp

    profile, state = await resolve_profile(
        model_id,
        model_manager,
        profile_registry,
        user=user,
        request_body=body,
        router_resolver=getattr(request.app.state, "router_resolver", None),
        request_state=request.state,
    )
    check_capability(state, capability, endpoint_label)

    merged_body = merge_profile_defaults(profile, body)
    merged_body = auto_truncate_pairs(state, forward_path, merged_body)
    # El worker que resolve_profile ha cargado: su clave incluye el preset de
    # runtime, que compute_worker_key(base, load_overrides) no ve.
    worker_key = state.model_id

    worker_pool = request.app.state.worker_pool
    try:
        result = await worker_pool.forward_request(
            worker_key,
            forward_path,
            to_backend_body(state, merged_body),
        )
    except httpx.HTTPStatusError as exc:
        raise_upstream_http_error(exc)
    except (InferenceTimeoutError, WorkerDegradedError, WorkerGoneError) as exc:
        raise_inference_dispatch_error(exc)

    resp_headers = await ocabra_response_headers(
        request, model_manager, worker_key, profile.base_model_id
    )
    return JSONResponse(content=result, headers=resp_headers)


@router.post(
    "/pooling", summary="Run pooling on a model", responses=NON_STREAMING_LOAD_RESPONSE_DOC
)
async def pooling(
    request: Request,
    user: Annotated[UserContext, Depends(get_openai_user)],
) -> Any:
    """
    Run pooling/embedding-style inference on a model configured with pooling support.
    """
    # Permissive early validation (REF-11/BUG-18): a missing ``model`` is a
    # clear 422; ``input`` and every other field pass through untouched.
    # ``/score``, ``/rerank`` and ``/classify`` already validate their shape
    # (and accept aliases a strict schema would reject), so they are left as-is.
    body = validate_body(PoolingRequest, await read_json_object(request))

    model_manager = get_model_manager(request)
    profile_registry = get_profile_registry(request)

    async def _federate(fed_model_id: str, fed_body: dict):
        return await try_proxy_json(
            request,
            model_id=fed_model_id,
            body=fed_body,
            federation_manager=get_federation_manager(request),
            model_manager=model_manager,
            profile_registry=profile_registry,
            logger=logger,
        )

    outcome = await run_request(
        request,
        descriptor=_POOLING_DESCRIPTOR,
        body=body,
        user=user,
        model_manager=model_manager,
        profile_registry=profile_registry,
        worker_pool=request.app.state.worker_pool,
        federate=_federate,
    )
    if not isinstance(outcome, RequestOutcome):
        # La federación sirvió la petición: devuelve la respuesta del peer.
        return outcome
    return JSONResponse(content=outcome.result, headers=outcome.response_headers)


@router.post("/score", summary="Score text pairs", responses=NON_STREAMING_LOAD_RESPONSE_DOC)
async def score(
    request: Request,
    user: Annotated[UserContext, Depends(get_openai_user)],
) -> Any:
    """
    Score pairs with a model exposing similarity/score support.
    """
    body = _normalize_score_request(await read_json_object(request))
    return await _resolve_and_forward(request, body, "score", "score", "/score", user)


@router.post(
    "/rerank", summary="Rerank documents for a query", responses=NON_STREAMING_LOAD_RESPONSE_DOC
)
async def rerank(
    request: Request,
    user: Annotated[UserContext, Depends(get_openai_user)],
) -> Any:
    """
    Rerank candidate documents against a query using a reranker-capable model.
    """
    body = _normalize_rerank_request(await read_json_object(request))
    return await _resolve_and_forward(request, body, "rerank", "rerank", "/rerank", user)


@router.post(
    "/classify",
    summary="Classify inputs with a classification model",
    responses=NON_STREAMING_LOAD_RESPONSE_DOC,
)
async def classify(
    request: Request,
    user: Annotated[UserContext, Depends(get_openai_user)],
) -> Any:
    """
    Run text classification on one or many inputs.
    """
    body = _normalize_classification_input(await read_json_object(request))
    return await _resolve_and_forward(
        request, body, "classification", "classification", "/classify", user
    )
