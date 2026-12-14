"""HTTP gateway routes for native audio, speech sessions, and translation APIs."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
import json
import time
from typing import Any
from urllib.parse import quote

import httpx
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .errors import NoEligibleModel, RequestError, UpstreamError
from .protocol_routing import MODEL_HEADER, gateway_authorized, protocol_candidates, upstream_connection, upstream_url
from .router import LLMRouter
from .schema import EndpointConfig, ModelConfig

MIB = 1024 * 1024
GEMINI_GENERATE = {"gemini", "gemini-generate"}
TRANSLATORS = {"deepl", "google-translate"}
AUDIO_PATHS = {
    "transcriptions": "transcription",
    "translations": "audio_translation",
    "speech": "speech",
}


@dataclass(slots=True)
class NativeCall:
    path: str
    body: dict[str, Any]
    params: dict[str, str] = field(default_factory=dict)
    files: list[tuple[str, tuple[str | None, Any, str | None]]] | None = None
    # Speech-translation WebRTC uses a short-lived credential to exchange SDP.
    translation_offer: str | None = None


def protocol_error(message: str, status: int, dialect: str = "openai") -> Response:
    headers = {"Cache-Control": "no-store"}
    if dialect == "deepl":
        payload: dict[str, Any] = {"message": message}
    elif dialect == "google":
        payload = {"error": {"code": status, "message": message}}
    else:
        kind = {400: "invalid_request_error", 401: "authentication_error", 503: "router_unavailable"}
        payload = {"error": {"message": message, "type": kind.get(status, "upstream_error")}}
    return JSONResponse(payload, status_code=status, headers=headers)


def media_type(request: Request) -> str:
    return request.headers.get("content-type", "").split(";", 1)[0].strip().lower()


def bounded_request(request: Request, limit: int, *, multipart: bool = False) -> Request:
    received = 0

    async def receive() -> dict[str, Any]:
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > limit:
            # Starlette closes partially buffered uploads on MultiPartException.
            error = MultiPartException if multipart else RequestError
            raise error("Request body exceeds the upload limit")
        return message

    return Request(request.scope, receive)


def object_json(value: str | bytes) -> dict[str, Any]:
    try:
        obj = json.loads(value)
    except (ValueError, UnicodeError, RecursionError):
        raise RequestError("Expected a valid JSON object") from None
    if not isinstance(obj, dict):
        raise RequestError("Expected a JSON object")
    return obj


async def json_body(request: Request, limit: int = MIB) -> dict[str, Any]:
    return object_json(await bounded_request(request, limit).body())


class NativeStream(StreamingResponse):
    """Keep a streaming upstream alive until ASGI finishes or disconnects."""

    def __init__(
        self, response: httpx.Response, client: httpx.AsyncClient, router: LLMRouter,
        model: ModelConfig, started: float, service: Any,
    ) -> None:
        self.response = response
        self.client = client
        self.runtime = router.runtime
        self.model = model
        self.started = started
        self.service = service
        self.outcome = "cancelled"
        headers = {name: response.headers[name] for name in ("content-type", "location") if name in response.headers}
        headers.update({"X-LLM-Router-Deployment": quote(model.id, safe=""), "Cache-Control": "no-store"})
        super().__init__(self.chunks(), status_code=response.status_code, headers=headers)

    async def chunks(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self.response.aiter_bytes():
                yield chunk
        except httpx.HTTPError:
            self.outcome = "interrupted"
            raise RuntimeError("Upstream response interrupted") from None
        else:
            self.outcome = "complete"

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                try:
                    await self.response.aclose()
                finally:
                    await self.client.aclose()
            finally:
                if self.outcome == "complete":
                    self.runtime.record_success(self.model.id, (time.monotonic() - self.started) * 1000)
                elif self.outcome == "interrupted":
                    self.runtime.record_failure(self.model.id, "Upstream response interrupted")
                else:
                    self.runtime.end_without_result(self.model.id)
                self.service.end_request()


async def dispatch(
    request: Request,
    operation: str,
    adapters: set[str],
    model_name: Any,
    build: Callable[[ModelConfig, EndpointConfig], NativeCall],
    *,
    dialect: str = "openai",
    convert: Callable[[bytes, EndpointConfig], Any] | None = None,
    creates_session: bool = False,
) -> Response:
    service = request.app.state.router_gateway
    service.begin_request()
    streaming = False
    try:
        try:
            router = await service.router()
            candidates = protocol_candidates(router, operation, adapters, request.headers.get(MODEL_HEADER, model_name))
        except (NoEligibleModel, RuntimeError) as exc:
            message = str(exc) if isinstance(exc, NoEligibleModel) else "Router is unavailable"
            return protocol_error(message, 503, dialect)

        for model in candidates:
            endpoint = router.config.endpoints[model.endpoint]
            call = build(model, endpoint)
            try:
                url = upstream_url(endpoint, call.path)
                headers, auth_params = upstream_connection(endpoint, request)
            except UpstreamError:
                continue  # Missing credentials or address; other backends may be ready.
            params = {**call.params, **auth_params}
            client = httpx.AsyncClient(timeout=endpoint.timeout_seconds, verify=endpoint.verify_tls, follow_redirects=False)
            response = None
            finished = False
            started = time.monotonic()
            router.runtime.begin(model.id)
            try:
                if call.translation_offer is not None:
                    response = await translation_webrtc(client, url, headers, params, call)
                else:
                    payload = {"json": call.body} if call.files is None else {"files": call.files}
                    query = client.build_request("POST", url, headers=headers, params=params, **payload)
                    response = await client.send(query, stream=True)
                status = response.status_code
                if status in {401, 403, 404, 408, 429, 456} or status >= 500:
                    router.runtime.record_failure(model.id, f"Upstream HTTP {status}")
                    finished = True
                    if not creates_session or status in {401, 403, 404, 429, 456}:
                        continue
                    return protocol_error("Upstream session creation failed", 502, dialect)
                if not response.is_success:
                    return protocol_error(f"Upstream rejected {operation.replace('_', ' ')} (HTTP {status})", 400, dialect)
                if convert is not None:
                    data = bytearray()
                    async for chunk in response.aiter_bytes():
                        data.extend(chunk)
                        if len(data) > 4 * MIB:
                            raise UpstreamError("Translation response exceeds the size limit")
                    result = convert(bytes(data), endpoint)
                    router.runtime.record_success(model.id, (time.monotonic() - started) * 1000)
                    finished = True
                    return JSONResponse(result, headers={"X-LLM-Router-Deployment": quote(model.id, safe=""), "Cache-Control": "no-store"})
                streamed = NativeStream(response, client, router, model, started, service)
                streaming = True
                return streamed
            except (httpx.HTTPError, httpx.InvalidURL, UpstreamError) as exc:
                router.runtime.record_failure(model.id, "Upstream request failed")
                finished = True
                if creates_session and not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)):
                    return protocol_error("Upstream session creation failed", 502, dialect)
            finally:
                if not streaming:
                    if not finished:
                        router.runtime.end_without_result(model.id)
                    try:
                        if response is not None:
                            await response.aclose()
                    finally:
                        await client.aclose()
        return protocol_error(f"No backend could serve {operation.replace('_', ' ')}", 503, dialect)
    except (ValueError, RequestError) as exc:
        return protocol_error(str(exc), 400, dialect)
    finally:
        if not streaming:
            service.end_request()


async def translation_webrtc(
    client: httpx.AsyncClient, url: str, headers: dict[str, str], params: dict[str, str], call: NativeCall,
) -> httpx.Response:
    async with client.stream("POST", url, headers=headers, params=params, json=call.body) as secret:
        if not secret.is_success:
            return httpx.Response(secret.status_code)
        content = bytearray()
        async for chunk in secret.aiter_bytes():
            content.extend(chunk)
            if len(content) > MIB:
                raise UpstreamError("Invalid upstream client secret response")
        try:
            key = object_json(bytes(content)).get("value")
        except RequestError:
            key = None
        if not isinstance(key, str) or not key or not key.isascii() or not key.isprintable():
            raise UpstreamError("Invalid upstream client secret response")
    headers = {name: value for name, value in headers.items() if name.lower() != "authorization"}
    headers.update({"Authorization": f"Bearer {key}", "Content-Type": "application/sdp"})
    offer = client.build_request("POST", url.removesuffix("/client_secrets") + "/calls", headers=headers, content=call.translation_offer)
    return await client.send(offer, stream=True)


async def openai_audio(request: Request) -> Response:
    if not gateway_authorized(request, "openai"):
        return protocol_error("Invalid or missing gateway API key", 401)
    action = request.path_params["action"]
    operation = AUDIO_PATHS.get(action)
    if operation is None:
        return protocol_error("Unknown audio operation", 404)
    try:
        if action == "speech":
            body = await json_body(request)
            if not isinstance(body.get("input"), str) or not body["input"].strip():
                raise RequestError("input must be non-empty text")
            return await dispatch(request, operation, {"openai-audio"}, body.get("model"), lambda model, _: NativeCall(
                "/audio/speech", {**body, "model": model.upstream_model},
            ))
        if media_type(request) != "multipart/form-data":
            raise RequestError("Audio uploads require multipart/form-data")
        bounded = bounded_request(request, 26 * MIB, multipart=True)
        async with bounded.form(max_files=1, max_fields=32) as form:
            audio = form.get("file")
            if not isinstance(audio, UploadFile) or not audio.size or audio.size > 25 * MIB:
                raise RequestError("file must be one non-empty audio upload of at most 25 MiB")
            fields = [(key, (None, value, None)) for key, value in form.multi_items() if key not in {"model", "file"} and isinstance(value, str)]
            await audio.seek(0)
            content = await audio.read()
            fields.append(("file", (audio.filename or "audio", content, audio.content_type or "application/octet-stream")))
            return await dispatch(request, operation, {"openai-audio"}, form.get("model"), lambda model, _: NativeCall(
                f"/audio/{action}", {}, files=[*fields, ("model", (None, model.upstream_model, None))],
            ))
    except (RequestError, HTTPException, MultiPartException, ClientDisconnect) as exc:
        message = getattr(exc, "detail", getattr(exc, "message", str(exc)))
        return protocol_error(message or "Audio request interrupted", 400)


async def gemini_generate(request: Request) -> Response:
    if not gateway_authorized(request, "google"):
        return protocol_error("Invalid or missing gateway API key", 401, "google")
    requested, _, action = request.path_params["model_action"].rpartition(":")
    if not requested or action not in {"generateContent", "streamGenerateContent"}:
        return protocol_error("Unknown Gemini operation", 404, "google")
    try:
        body = await json_body(request, 20 * MIB)
        if not isinstance(body.get("contents"), (list, dict)) or not body["contents"]:
            raise RequestError("contents must be present")
        params = {"alt": "sse"} if action == "streamGenerateContent" else {}
        return await dispatch(request, "gemini_generate", GEMINI_GENERATE, requested, lambda model, _: NativeCall(
            f"/models/{quote(model.upstream_model.removeprefix('models/'), safe='')}:{action}", body, params,
        ), dialect="google")
    except (RequestError, ClientDisconnect) as exc:
        return protocol_error(str(exc) or "Gemini request interrupted", 400, "google")


async def openai_session(request: Request) -> Response:
    path = request.url.path.removeprefix(request.scope.get("root_path", "")).removeprefix("/v1")
    issues_key = path.endswith("/client_secrets")
    if not gateway_authorized(request, "openai", require_key=issues_key):
        return protocol_error("Invalid or missing gateway API key", 401)
    translating = path.startswith("/realtime/translations/")
    operation = "openai_live" if path == "/live/sessions" else "realtime_translation" if translating else "realtime"
    try:
        offer = None
        if path == "/live/sessions" or issues_key:
            body = await json_body(request)
            session = body.get("session", {})
        elif media_type(request) == "multipart/form-data":
            async with bounded_request(request, MIB, multipart=True).form(max_files=0, max_fields=2) as form:
                offer, raw_session = form.get("sdp"), form.get("session", "{}")
                session = object_json(raw_session)
        elif media_type(request) == "application/sdp":
            offer = (await bounded_request(request, MIB).body()).decode("utf-8")
            language = request.query_params.get("target_language")
            session = {"audio": {"output": {"language": language}}} if translating and language else {}
        else:
            raise RequestError("Expected multipart SDP and session fields or an application/sdp offer")
        if not isinstance(session, Mapping):
            raise RequestError("session must be a JSON object")
        if path.endswith("/calls") and (not isinstance(offer, str) or not offer.strip()):
            raise RequestError("An SDP offer is required")

        def build(model: ModelConfig, _: EndpointConfig) -> NativeCall:
            configured = {**session, "model": model.upstream_model}
            if path == "/live/sessions" or issues_key:
                if operation == "realtime" and issues_key:
                    configured.setdefault("type", "realtime")
                return NativeCall(path, {**body, "session": configured})
            if translating:
                return NativeCall("/realtime/translations/client_secrets", {"session": configured}, translation_offer=offer)
            configured.setdefault("type", "realtime")
            return NativeCall(path, {}, files=[("sdp", (None, offer, None)), ("session", (None, json.dumps(configured), None))])

        return await dispatch(request, operation, {"openai-realtime"}, session.get("model"), build, creates_session=True)
    except (ValueError, RequestError, HTTPException, MultiPartException, ClientDisconnect) as exc:
        return protocol_error(str(exc) or "Session request interrupted", 400)


HTTP_PROTOCOL_ROUTES = [
    Route("/v1/audio/{action}", openai_audio, methods=["POST"]),
    Route("/v1beta/models/{model_action}", gemini_generate, methods=["POST"]),
    *(Route(f"/v1{path}", openai_session, methods=["POST"]) for path in (
        "/realtime/calls", "/realtime/client_secrets", "/realtime/translations/calls",
        "/realtime/translations/client_secrets", "/live/sessions",
    )),
]
