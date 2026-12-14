"""Route Wyoming TCP connections to speech and wake-word services."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass
import json
import os
import time
from typing import Any
from urllib.parse import urlsplit

from .errors import NoEligibleModel, RequestError
from .protocol_routing import protocol_candidates
from .router import LLMRouter
from .schema import EndpointConfig, ModelConfig

OPERATIONS = {
    "transcribe": "wyoming_asr",
    "synthesize": "wyoming_tts",
    "synthesize-start": "wyoming_tts",
    "detect": "wyoming_wake",
    "audio-start": "wyoming_wake",
}
PROGRAMS = {"wyoming_asr": "asr", "wyoming_tts": "tts", "wyoming_wake": "wake"}
FRAME_LIMIT = 64 * 1024
IO_TIMEOUT = 120
CLIENT_LIMIT = 64


@dataclass(slots=True)
class Frame:
    kind: str
    data: dict[str, Any]
    wire: bytes


def encoded_event(kind: str, data: dict[str, Any] | None = None) -> bytes:
    return json.dumps({"type": kind, "data": data or {}}).encode("utf-8") + b"\n"


async def receive_frame(reader: asyncio.StreamReader, timeout: float) -> Frame:
    async def read() -> Frame:
        line = await reader.readline()
        if not line:
            raise EOFError
        header = json.loads(line)
        if not isinstance(header, dict) or not isinstance(header.get("type"), str):
            raise ValueError("Invalid Wyoming event")
        data = header.get("data", {})
        if not isinstance(data, dict):
            raise ValueError("Invalid Wyoming event data")
        lengths = [header.get(key, 0) for key in ("data_length", "payload_length")]
        if any(type(value) is not int or not 0 <= value <= FRAME_LIMIT for value in lengths):
            raise ValueError("Invalid Wyoming event length")
        extra = await reader.readexactly(lengths[0])
        payload = await reader.readexactly(lengths[1])
        if extra:
            additional = json.loads(extra)
            if not isinstance(additional, dict):
                raise ValueError("Invalid Wyoming additional event data")
            data = {**data, **additional}
        return Frame(header["type"], data, line + extra + payload)

    return await asyncio.wait_for(read(), timeout)


async def connect_backend(endpoint: EndpointConfig) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    url = urlsplit(endpoint.base_url)
    if (url.scheme != "tcp" or not url.hostname or not url.port or url.path not in {"", "/"}
            or url.username is not None or url.query or url.fragment):
        raise ValueError("Wyoming deployments require a tcp://host:port address")
    return await asyncio.wait_for(asyncio.open_connection(url.hostname, url.port), endpoint.timeout_seconds)


async def close_writer(writer: asyncio.StreamWriter) -> None:
    writer.close()
    with suppress(OSError, asyncio.TimeoutError):
        await asyncio.wait_for(writer.wait_closed(), 3)


async def describe_backend(endpoint: EndpointConfig) -> dict[str, Any]:
    try:
        reader, writer = await connect_backend(endpoint)
        try:
            writer.write(encoded_event("describe"))
            await asyncio.wait_for(writer.drain(), endpoint.timeout_seconds)
            info = await receive_frame(reader, endpoint.timeout_seconds)
            return info.data if info.kind == "info" else {}
        finally:
            await close_writer(writer)
    except (OSError, EOFError, asyncio.TimeoutError, ValueError):
        return {}


async def describe(router: LLMRouter) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, tuple[ModelConfig, ...]] = {}
    for operation in PROGRAMS:
        try:
            groups[operation] = protocol_candidates(router, operation, {"wyoming"})
        except NoEligibleModel:
            groups[operation] = ()
    endpoints = tuple(dict.fromkeys(model.endpoint for models in groups.values() for model in models))
    results = await asyncio.gather(*(describe_backend(router.config.endpoints[name]) for name in endpoints))
    by_endpoint = dict(zip(endpoints, results))
    programs: dict[str, list[dict[str, Any]]] = {}
    for operation, models in groups.items():
        field = PROGRAMS[operation]
        selected: dict[str, dict[str, Any]] = {}
        for model in models:
            entries = by_endpoint[model.endpoint].get(field, [])
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("name") == model.upstream_model:
                        selected.setdefault(model.upstream_model, entry)
        programs[field] = list(selected.values())
    return programs


async def relay(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
    backend_reader: asyncio.StreamReader, backend_writer: asyncio.StreamWriter,
) -> float | None:
    first_response = None

    async def send_audio() -> None:
        while chunk := await asyncio.wait_for(reader.read(FRAME_LIMIT), IO_TIMEOUT):
            backend_writer.write(chunk)
            await asyncio.wait_for(backend_writer.drain(), IO_TIMEOUT)
        if backend_writer.can_write_eof():
            backend_writer.write_eof()

    async def send_result() -> None:
        nonlocal first_response
        # A wake-word detector can receive speech indefinitely before responding.
        while chunk := await backend_reader.read(FRAME_LIMIT):
            if first_response is None:
                first_response = time.monotonic()
            writer.write(chunk)
            await asyncio.wait_for(writer.drain(), IO_TIMEOUT)

    outbound = asyncio.create_task(send_audio())
    inbound = asyncio.create_task(send_result())
    try:
        done, _ = await asyncio.wait((outbound, inbound), return_when=asyncio.FIRST_COMPLETED)
        if outbound in done:
            outbound.result()
            await asyncio.wait_for(inbound, IO_TIMEOUT)
        else:
            await inbound
        return first_response
    finally:
        for task in (inbound, outbound):
            task.cancel()
        await asyncio.gather(inbound, outbound, return_exceptions=True)


class WyomingGateway:
    def __init__(self, service: Any) -> None:
        self.service = service
        self.server: asyncio.Server | None = None
        self.clients: set[asyncio.Task[Any]] = set()

    async def start(self) -> None:
        port = os.getenv("LLM_ROUTER_WYOMING_PORT", "").strip()
        if port:
            host = os.getenv("LLM_ROUTER_WYOMING_HOST", "127.0.0.1")
            self.server = await asyncio.start_server(self.handle, host, int(port), limit=FRAME_LIMIT)

    async def close(self) -> None:
        if self.server is not None:
            self.server.close()
        clients = tuple(self.clients)
        for task in clients:
            task.cancel()
        await asyncio.gather(*clients, return_exceptions=True)
        if self.server is not None:
            await self.server.wait_closed()
            self.server = None

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is None or len(self.clients) >= CLIENT_LIMIT:
            await close_writer(writer)
            return
        self.clients.add(task)
        self.service.begin_request()
        try:
            await self.handle_events(reader, writer)
        except EOFError:
            pass
        except (NoEligibleModel, RequestError, RuntimeError, OSError, asyncio.TimeoutError, ValueError):
            with suppress(OSError, asyncio.TimeoutError):
                writer.write(encoded_event("error", {"text": "Wyoming request failed or no backend was available"}))
                await asyncio.wait_for(writer.drain(), 3)
        finally:
            try:
                await close_writer(writer)
            finally:
                self.clients.discard(task)
                self.service.end_request()

    async def handle_events(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        selection = None
        while True:
            event = await receive_frame(reader, IO_TIMEOUT)
            router = await self.service.router()
            if event.kind == "describe":
                writer.write(encoded_event("info", await describe(router)))
                await asyncio.wait_for(writer.drain(), IO_TIMEOUT)
            elif event.kind == "select-program":
                selection = event
            else:
                break
        operation = OPERATIONS.get(event.kind)
        if operation is None:
            raise RequestError("Unknown Wyoming request event")
        selected = selection.data.get("name") if selection is not None else None
        models = protocol_candidates(router, operation, {"wyoming"}, selected)
        for model in models:
            endpoint = router.config.endpoints[model.endpoint]
            started = time.monotonic()
            router.runtime.begin(model.id)
            try:
                backend_reader, backend_writer = await connect_backend(endpoint)
            except (OSError, asyncio.TimeoutError, ValueError):
                router.runtime.record_failure(model.id, "Wyoming backend connection failed")
                continue
            except BaseException:
                router.runtime.end_without_result(model.id)
                raise
            try:
                if selection is not None:
                    backend_writer.write(selection.wire)
                backend_writer.write(event.wire)
                await asyncio.wait_for(backend_writer.drain(), endpoint.timeout_seconds)
                first_response = await relay(reader, writer, backend_reader, backend_writer)
                if first_response is not None:
                    latency_ms = (first_response - started) * 1000
                    router.runtime.record_success(model.id, latency_ms, first_token_ms=latency_ms)
                else:
                    router.runtime.end_without_result(model.id)
                return
            except (OSError, asyncio.TimeoutError):
                router.runtime.record_failure(model.id, "Wyoming connection interrupted")
                raise
            except BaseException:
                router.runtime.end_without_result(model.id)
                raise
            finally:
                await close_writer(backend_writer)
        raise NoEligibleModel("No Wyoming backend could connect")
