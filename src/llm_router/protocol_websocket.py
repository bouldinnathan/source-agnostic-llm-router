"""Stateful OpenAI Realtime and Gemini Live gateway WebSockets."""

from __future__ import annotations

import asyncio
from functools import partial
import json
import ssl
import time
from typing import Any, Callable

import httpx
from starlette.routing import WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect, WebSocketState
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, ConnectionClosedOK, WebSocketException

from .errors import NoEligibleModel, RequestError, UpstreamError
from .protocol_http import object_json
from .protocol_routing import MODEL_HEADER, gateway_authorized, protocol_candidates, upstream_connection, upstream_url

GEMINI_LIVE_PATH = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
FRAME_LIMIT = 4 * 1024 * 1024


async def read_frame(socket: WebSocket) -> str | bytes:
    event = await socket.receive()
    if event["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(event.get("code", 1000))
    message = event.get("text")
    message = event.get("bytes", b"") if message is None else message
    if len(message) > FRAME_LIMIT:
        raise RequestError("WebSocket frame exceeds the size limit")
    return message


async def send_frame(socket: WebSocket, frame: str | bytes) -> None:
    if isinstance(frame, str):
        await socket.send_text(frame)
    else:
        await socket.send_bytes(frame)


async def relay(
    socket: WebSocket, upstream: ClientConnection, upstream_frame: Callable[[str | bytes], str | bytes] | None,
) -> None:
    async def to_upstream() -> None:
        while True:
            frame = await read_frame(socket)
            await upstream.send(upstream_frame(frame) if upstream_frame else frame)

    async def to_client() -> None:
        while True:
            await send_frame(socket, await upstream.recv())

    tasks = [asyncio.create_task(to_upstream()), asyncio.create_task(to_client())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            if task in done:
                task.result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def transcription_settings(frame: str | bytes, model: str) -> str | bytes:
    event = object_json(frame)
    if event.get("type") == "session.update":
        session = event.get("session", {})
        audio = session.get("audio", {}) if isinstance(session, dict) else {}
        stream = audio.get("input", {}) if isinstance(audio, dict) else {}
        options = stream.get("transcription") if isinstance(stream, dict) else None
        if isinstance(options, dict):
            options["model"] = model
            return json.dumps(event)
    return frame


async def live_socket(socket: WebSocket) -> None:
    path = socket.url.path.removeprefix(socket.scope.get("root_path", ""))
    gemini = path == GEMINI_LIVE_PATH
    live = path == "/v1/live/sessions"
    transcribing = path == "/v1/realtime" and socket.query_params.get("intent") == "transcription"
    dialect = "google" if gemini else "openai"
    if not gateway_authorized(socket, dialect):
        await socket.close(code=1008, reason="Invalid or missing gateway API key")
        return

    offered = socket.scope.get("subprotocols", [])
    await socket.accept(subprotocol="realtime" if not gemini and "realtime" in offered else None)
    service = socket.app.state.router_gateway
    service.begin_request()
    try:
        initial = None
        model_name = socket.query_params.get("model")
        if gemini or live:
            initial = object_json(await asyncio.wait_for(read_frame(socket), 15))
            if gemini:
                session = initial.get("setup")
            else:
                session = initial.get("session") if initial.get("type") == "session.start" else None
            if not isinstance(session, dict):
                raise RequestError("Expected a Gemini setup message" if gemini else "Expected an OpenAI session.start message")
            model_name = session.get("model", model_name)
            if gemini and isinstance(model_name, str):
                model_name = model_name.removeprefix("models/")
        selected = socket.headers.get(MODEL_HEADER, model_name)
        call_id = socket.query_params.get("call_id")
        if call_id and (gemini or not isinstance(selected, str) or not selected.startswith("deployment:")):
            raise RequestError("A sideband connection requires a pinned deployment in X-LLM-Router-Model")
        operation = {
            GEMINI_LIVE_PATH: "gemini_live", "/v1/live/sessions": "openai_live",
            "/v1/realtime/translations": "realtime_translation",
        }.get(path, "realtime_transcription" if transcribing else "realtime")
        try:
            router = await service.router()
        except RuntimeError:
            await socket.close(code=1013, reason="Router is unavailable")
            return
        candidates = protocol_candidates(router, operation, {"gemini-live" if gemini else "openai-realtime"}, selected)
        for model in candidates:
            endpoint = router.config.endpoints[model.endpoint]
            try:
                headers, auth_params = upstream_connection(endpoint, socket)
                upstream_path = path if gemini else path.removeprefix("/v1")
                url = upstream_url(endpoint, upstream_path, websocket=True)
            except UpstreamError:
                continue
            params = dict(auth_params)
            if call_id:
                params["call_id"] = call_id
            elif transcribing:
                params["intent"] = "transcription"
            elif not gemini and not live:
                params["model"] = model.upstream_model
            url = str(httpx.URL(url, params=params))
            tls: dict[str, Any] = {}
            if url.startswith("wss://") and not endpoint.verify_tls:
                context = ssl.create_default_context()
                context.check_hostname = False
                context.verify_mode = ssl.CERT_NONE
                tls["ssl"] = context

            started = time.monotonic()
            router.runtime.begin(model.id)
            established = False
            outcome = "cancelled"
            ready_ms = 0.0
            try:
                async with connect(
                    url, additional_headers=headers, open_timeout=endpoint.timeout_seconds,
                    close_timeout=3, max_size=FRAME_LIMIT, proxy=None, **tls,
                ) as upstream:
                    if initial is not None:
                        if gemini:
                            name = "models/" + model.upstream_model.removeprefix("models/")
                            setup = {**initial["setup"], "model": name}
                            await upstream.send(json.dumps({**initial, "setup": setup}))
                        else:
                            setup = {**initial["session"], "model": model.upstream_model}
                            await upstream.send(json.dumps({**initial, "session": setup}))
                    if not call_id:
                        first = await asyncio.wait_for(upstream.recv(), endpoint.timeout_seconds)
                        event = object_json(first)
                        if event.get("type") == "error" or "error" in event or (gemini and "setupComplete" not in event):
                            raise UpstreamError("Upstream rejected session setup")
                        established = True
                        await send_frame(socket, first)
                    established = True
                    ready_ms = (time.monotonic() - started) * 1000
                    rewrite = partial(transcription_settings, model=model.upstream_model) if transcribing else None
                    await relay(socket, upstream, rewrite)
            except (WebSocketDisconnect, ConnectionClosedOK):
                outcome = "complete" if established else "failed"
            except (OSError, asyncio.TimeoutError, WebSocketException, UpstreamError, RequestError) as exc:
                if isinstance(exc, RequestError) and established:
                    await socket.close(code=1009, reason="WebSocket frame exceeds the size limit")
                    return
                outcome = "failed"
            finally:
                if outcome == "complete":
                    router.runtime.record_success(model.id, ready_ms, first_token_ms=ready_ms)
                elif outcome == "failed":
                    router.runtime.record_failure(model.id, "Upstream voice session failed")
                else:
                    router.runtime.end_without_result(model.id)
            if established:
                if socket.client_state is not WebSocketState.DISCONNECTED:
                    code = 1000 if outcome == "complete" else 1011
                    await socket.close(code=code)
                return
        await socket.close(code=1013, reason="No backend could start the voice session")
    except (RequestError, ValueError, asyncio.TimeoutError):
        await socket.close(code=1008, reason="Invalid or missing voice session setup")
    except NoEligibleModel:
        await socket.close(code=1013, reason="No backend is configured for this voice protocol")
    except (WebSocketDisconnect, ConnectionClosed):
        pass
    finally:
        service.end_request()


WEBSOCKET_PROTOCOL_ROUTES = [
    WebSocketRoute(path, live_socket) for path in (
        "/v1/realtime", "/v1/realtime/translations", "/v1/live/sessions", GEMINI_LIVE_PATH,
    )
]
