"""Rank deployments for native API requests and build upstream connections."""

from __future__ import annotations

from dataclasses import replace
import hmac
import os
from typing import Any, Collection
from urllib.parse import urlsplit

from starlette.requests import HTTPConnection

from .adapters.base import BaseHTTPAdapter, HOP_HEADER
from .adapters.gemini import GeminiGenerateContentAdapter
from .aliases import DEPLOYMENT_PREFIX, build_aliases
from .errors import NoEligibleModel, RequestError, UpstreamError
from .peers import hops_from_header
from .protocols import NATIVE_OPERATIONS
from .router import LLMRouter
from .schema import EndpointConfig, ModelConfig, QueryRequest

MODEL_HEADER = "x-llm-router-model"


def protocol_candidates(
    router: LLMRouter,
    operation: str,
    adapters: Collection[str],
    requested: Any = None,
) -> tuple[ModelConfig, ...]:
    if requested is None:
        requested = "auto"
    if not isinstance(requested, str) or not 0 < len(requested) <= 256 or not requested.isprintable():
        raise RequestError("model must be a short printable model name")

    models = tuple(
        model for model in router.config.models
        if model.enabled and (endpoint := router.config.endpoints[model.endpoint]).adapter in adapters
        and credentials_available(endpoint)
        and (
            endpoint.adapter not in NATIVE_OPERATIONS
            or model.capabilities.get(operation, 0) >= router.config.policy.capability_threshold
        )
    )
    query = QueryRequest.from_prompt(operation, max_tokens=1, allowed_deployments=tuple(model.id for model in models))
    if requested not in {"auto", f"auto:{operation}"}:
        strategy = requested.removeprefix("auto:")
        if requested.startswith("auto:") and strategy in router.config.policy.strategies:
            query = replace(query, strategy=strategy)
        else:
            config = replace(router.config, models=models)
            alias = build_aliases(config, native=True).get(requested)
            if alias is not None:
                query = alias.apply(query)
            else:
                deployment_id = requested.removeprefix(DEPLOYMENT_PREFIX)
                exact = tuple(model.id for model in models if model.id == deployment_id)
                upstream = () if requested.startswith(DEPLOYMENT_PREFIX) else tuple(
                    model.id for model in models if model.upstream_model == requested
                )
                query = replace(query, allowed_deployments=exact or upstream)
    try:
        ranked = router.ranker.rank(query, native=True).candidates
    except NoEligibleModel:
        raise NoEligibleModel(f"No available deployment for {operation.replace('_', ' ')}") from None
    return tuple(candidate.model for candidate in ranked[:router.config.policy.max_attempts])


def credentials_available(endpoint: EndpointConfig) -> bool:
    return (endpoint.auth.scheme or "").lower() == "none" or bool(endpoint.auth.key_env and os.getenv(endpoint.auth.key_env))


def upstream_connection(
    endpoint: EndpointConfig, connection: HTTPConnection,
) -> tuple[dict[str, str], dict[str, str]]:
    driver = GeminiGenerateContentAdapter() if endpoint.adapter in {"gemini", "gemini-generate"} else BaseHTTPAdapter()
    headers, params = driver.connection_metadata(endpoint, {})
    headers[HOP_HEADER] = str(hops_from_header(connection.headers.get(HOP_HEADER)) + 1)
    for name in ("accept", "openai-safety-identifier"):
        if name in connection.headers and name not in {key.lower() for key in headers}:
            headers[name] = connection.headers[name]
    return headers, params


def upstream_url(endpoint: EndpointConfig, path: str, *, websocket: bool = False) -> str:
    base = urlsplit(endpoint.base_url)
    allowed = {"http", "https", "ws", "wss"} if websocket else {"http", "https"}
    if base.scheme not in allowed or not base.hostname or base.username is not None or base.query or base.fragment:
        raise UpstreamError("Invalid protocol backend address", retryable=False, kind="configuration")
    if websocket:
        base = base._replace(scheme={"http": "ws", "https": "wss"}.get(base.scheme, base.scheme))
    # The caller supplies a fixed API route and URL-encodes any model name in it.
    return base.geturl().rstrip("/") + path


def gateway_authorized(connection: HTTPConnection, dialect: str, *, require_key: bool = False) -> bool:
    expected = os.environ.get("LLM_ROUTER_GATEWAY_API_KEY")
    if not expected:
        return not require_key
    value = connection.headers.get("authorization", "")
    supplied = value[7:] if value.lower().startswith("bearer ") else ""
    if not supplied and dialect == "deepl" and value.lower().startswith("deepl-auth-key "):
        supplied = value[len("DeepL-Auth-Key "):]
    if not supplied and dialect == "google":
        supplied = connection.headers.get("x-goog-api-key", "")
    return bool(supplied) and hmac.compare_digest(supplied.encode(), expected.encode())
