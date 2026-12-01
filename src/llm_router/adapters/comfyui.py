"""Run configured image workflows on a self-hosted ComfyUI server."""

from __future__ import annotations

import asyncio
import copy
import json
import re
import secrets
import ssl
from contextlib import AsyncExitStack
from typing import Any, Mapping
from urllib.parse import urlencode, urlsplit, urlunsplit
from uuid import uuid4

import httpx

from ..errors import UpstreamError
from ..images import MAX_IMAGE_BODY_BYTES, MAX_IMAGE_BYTES, ImageWorkflow, image_format
from ..schema import EndpointConfig, ModelConfig, QueryRequest, UpstreamResult
from .base import STREAM_TIMEOUTS, BaseHTTPAdapter

POLL_SECONDS = 1.0


try:
    from websockets.asyncio.client import ClientConnection, connect
    from websockets.exceptions import WebSocketException
except ImportError:  # An older environment can still use the native HTTP API.
    _ComfySocket = None
    _SOCKET_ERRORS = (OSError,)
else:
    _SOCKET_ERRORS = (OSError, WebSocketException)

    class _ComfySocket(connect):
        def process_redirect(self, exc: Exception) -> Exception:
            # The handshake can carry operator credentials.
            return exc


class ComfyUIAdapter(BaseHTTPAdapter):
    default_auth_scheme = "none"

    def __init__(self, *, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.transport = transport

    async def complete(
        self, endpoint: EndpointConfig, model: ModelConfig, request: QueryRequest,
    ) -> UpstreamResult:
        job = request.image
        workflow = model.image_workflows.get(job.operation) if job else None
        if job is None or workflow is None or workflow.exclusion(job) is not None:
            raise UpstreamError("No compatible ComfyUI workflow", kind="configuration")
        url = urlsplit(endpoint.base_url)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                or url.query or url.fragment):
            raise UpstreamError("Invalid ComfyUI base URL", kind="configuration")
        headers, params = self.connection_metadata(endpoint, {"Accept": "application/json"})
        session = str(uuid4())
        may_have_submitted = False

        async def run() -> tuple[bytes, ...]:
            nonlocal may_have_submitted
            async with httpx.AsyncClient(
                base_url=endpoint.base_url.rstrip("/") + "/", headers=headers,
                params=params, timeout=endpoint.timeout_seconds, verify=endpoint.verify_tls,
                follow_redirects=False, transport=self.transport,
            ) as client, AsyncExitStack() as sockets:
                graph = copy.deepcopy(workflow.nodes)
                values: dict[str, Any] = {"prompt": request.prompt_text, "batch_size": job.count}
                if job.size is not None:
                    values["width"], values["height"] = job.size
                if "seed" in workflow.bindings:
                    values["seed"] = secrets.randbits(63)
                if job.mask is not None:
                    values["mask"] = await self._upload(client, job.mask)
                for (node, key), image in zip(workflow.images, job.images):
                    graph[node]["inputs"][key] = await self._upload(client, image)
                for name, value in values.items():
                    if name in workflow.bindings:
                        node, key = workflow.bindings[name]
                        graph[node]["inputs"][key] = value

                socket = await self._open_socket(sockets, endpoint, headers, params, session)
                may_have_submitted = True
                try:
                    response = await client.post("prompt", json={"prompt": graph, "client_id": session})
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    may_have_submitted = False
                    raise
                if 400 <= response.status_code < 500 and response.status_code != 408:
                    may_have_submitted = False
                submitted = _json_response(response, "workflow submission", failover=not may_have_submitted)
                prompt_id = submitted.get("prompt_id")
                if not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id):
                    raise UpstreamError("ComfyUI returned no valid job ID", retryable=False, failover=False)
                try:
                    history = await self._wait_for_history(client, socket, prompt_id)
                except asyncio.CancelledError:
                    await self._remove_queued_job(client, prompt_id)
                    raise
                return await self._download(client, workflow, history, job.count, job.output_format)

        limits = STREAM_TIMEOUTS.get()
        timeout = min(endpoint.timeout_seconds, limits.total) if limits and limits.total else endpoint.timeout_seconds
        try:
            images = await asyncio.wait_for(run(), timeout=timeout)
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise UpstreamError(
                "ComfyUI image request timed out", kind="timeout", failover=not may_have_submitted,
            ) from exc
        except httpx.HTTPError as exc:
            raise UpstreamError(
                "ComfyUI image request failed over HTTP", kind="connection", failover=not may_have_submitted,
            ) from exc
        return UpstreamResult(text="", finish_reason="stop", images=images)

    @staticmethod
    async def _open_socket(
        stack: AsyncExitStack, endpoint: EndpointConfig, headers: Mapping[str, str],
        params: Mapping[str, str], session: str,
    ) -> ClientConnection | None:
        if _ComfySocket is None:
            return None
        url = urlsplit(endpoint.base_url.rstrip("/") + "/ws")
        scheme = "wss" if url.scheme == "https" else "ws"
        uri = urlunsplit((scheme, url.netloc, url.path, urlencode({**params, "clientId": session}), ""))
        tls = {"ssl": ssl._create_unverified_context()} if scheme == "wss" and not endpoint.verify_tls else {}
        try:
            return await stack.enter_async_context(_ComfySocket(
                uri, additional_headers=headers, open_timeout=min(2.0, endpoint.timeout_seconds),
                close_timeout=0.5, max_size=MAX_IMAGE_BYTES, **tls,
            ))
        except (*_SOCKET_ERRORS, asyncio.TimeoutError, ValueError):
            return None  # Polling also works through reverse proxies without WebSocket support.

    @staticmethod
    async def _upload(client: httpx.AsyncClient, image: bytes) -> str:
        file_format = image_format(image)
        if file_format is None or len(image) > MAX_IMAGE_BYTES:
            raise UpstreamError("Invalid ComfyUI input image", kind="configuration")
        response = await client.post(
            "upload/image", data={"type": "input", "overwrite": "false"},
            files={"image": (f"llm-router-{uuid4().hex}.{file_format}", image, f"image/{file_format}")},
        )
        result = _json_response(response, "image upload")
        name, subfolder = result.get("name"), result.get("subfolder", "")
        if not isinstance(name, str) or not _filename_component(name) or not isinstance(subfolder, str):
            raise UpstreamError("ComfyUI returned an invalid upload reference", retryable=False)
        if subfolder and not all(_filename_component(part) for part in subfolder.split("/")):
            raise UpstreamError("ComfyUI returned an invalid upload reference", retryable=False)
        return f"{subfolder}/{name}" if subfolder else name

    @staticmethod
    async def _wait_for_history(
        client: httpx.AsyncClient, socket: ClientConnection | None, prompt_id: str,
    ) -> Mapping[str, Any]:
        while True:
            response = await client.get(f"history/{prompt_id}")
            history = _json_response(response, "job history", failover=False)
            if prompt_id in history:
                record = history[prompt_id]
                if not isinstance(record, Mapping):
                    raise UpstreamError("Invalid ComfyUI job history", retryable=False, failover=False)
                status = record.get("status")
                if isinstance(status, Mapping) and status.get("status_str") == "error":
                    raise UpstreamError("ComfyUI workflow execution failed", kind="adapter")
                return record
            if socket is None:
                await asyncio.sleep(POLL_SECONDS)
            else:
                try:
                    await asyncio.wait_for(_wait_for_completion(socket, prompt_id), timeout=POLL_SECONDS)
                except asyncio.TimeoutError:
                    pass
                except _SOCKET_ERRORS:
                    socket = None

    @staticmethod
    async def _remove_queued_job(client: httpx.AsyncClient, prompt_id: str) -> None:
        # /queue delete is targeted across ComfyUI versions. Older /interrupt
        # handlers accept a job ID but can interrupt a different running job.
        try:
            await asyncio.wait_for(client.post("queue", json={"delete": [prompt_id]}), timeout=0.5)
        except (httpx.HTTPError, asyncio.TimeoutError):
            pass

    @staticmethod
    async def _download(
        client: httpx.AsyncClient, workflow: ImageWorkflow, history: Mapping[str, Any],
        count: int, output_format: str | None,
    ) -> tuple[bytes, ...]:
        outputs = history.get("outputs", {})
        records = outputs if isinstance(outputs, Mapping) else {}
        if workflow.output_node is not None:
            records = {workflow.output_node: records.get(workflow.output_node)}
        images: list[bytes] = []
        total = 0
        for record in records.values():
            files = record.get("images") if isinstance(record, Mapping) else None
            if not isinstance(files, list):
                continue
            for item in files:
                if not isinstance(item, Mapping) or not isinstance(item.get("filename"), str):
                    continue
                file_type = item.get("type", "output")
                subfolder = item.get("subfolder", "")
                if file_type not in ("output", "temp") or not isinstance(subfolder, str):
                    continue
                params = {"filename": item["filename"], "type": file_type, "subfolder": subfolder}
                async with client.stream("GET", "view", params={**client.params, **params}) as response:
                    _check_status(response, "image download", failover=False)
                    content = bytearray()
                    limit = min(MAX_IMAGE_BYTES, MAX_IMAGE_BODY_BYTES - total)
                    async for chunk in response.aiter_bytes():
                        if len(content) + len(chunk) > limit:
                            raise UpstreamError("ComfyUI output exceeds the image size limit", failover=False)
                        content.extend(chunk)
                file_format = image_format(content)
                if file_format is None or (output_format and file_format != output_format):
                    raise UpstreamError("ComfyUI returned an unexpected image format", failover=False)
                images.append(bytes(content))
                total += len(content)
                if len(images) == count:
                    return tuple(images)
        raise UpstreamError("ComfyUI workflow returned too few images", retryable=False, failover=False)


def _filename_component(value: str) -> bool:
    return bool(value and value not in {".", ".."} and "/" not in value and "\\" not in value and value.isprintable())


async def _wait_for_completion(socket: ClientConnection, prompt_id: str) -> None:
    while True:
        message = await socket.recv()
        if not isinstance(message, str):
            continue  # ComfyUI sends previews as binary frames.
        try:
            event = json.loads(message)
        except ValueError:
            continue
        data = event.get("data") if isinstance(event, Mapping) else None
        if not isinstance(data, Mapping) or data.get("prompt_id") != prompt_id:
            continue
        event_type = event.get("type")
        if (event_type in ("execution_success", "execution_error", "execution_interrupted")
                or (event_type == "executing" and data.get("node") is None)):
            return


def _check_status(response: httpx.Response, operation: str, *, failover: bool) -> None:
    if not response.is_success:
        raise UpstreamError(
            f"ComfyUI {operation} returned HTTP {response.status_code}",
            status_code=response.status_code, retryable=response.status_code >= 500, failover=failover,
        )


def _json_response(response: httpx.Response, operation: str, *, failover: bool = True) -> Mapping[str, Any]:
    _check_status(response, operation, failover=failover)
    try:
        data = response.json()
    except ValueError:
        data = None
    if not isinstance(data, Mapping):
        raise UpstreamError(f"Invalid ComfyUI {operation} response", retryable=False, failover=failover)
    return data
