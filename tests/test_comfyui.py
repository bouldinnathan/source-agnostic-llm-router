from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

from llm_router.adapters import AdapterRegistry
from llm_router.adapters import comfyui
from llm_router.config import config_from_mapping
from llm_router.errors import ConfigError
from llm_router.gateway import RouterGateway, create_app
from llm_router.health import probe_endpoints
from llm_router.peers import fleet_listing
from llm_router.router import LLMRouter
from llm_router.schema import QueryRequest


PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jHw8AAAAASUVORK5CYII="
)


@pytest.fixture
def image_config(tmp_path):  # type: ignore[no-untyped-def]
    graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "template"}},
        "2": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
        "3": {"class_type": "KSampler", "inputs": {"seed": 5}},
        "4": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
        "5": {"class_type": "SaveImage", "inputs": {}},
        "6": {"class_type": "LoadImage", "inputs": {"image": "mask.png"}},
    }
    bindings = {
        "file": "workflow.json", "prompt": "1.text", "width": "2.width", "height": "2.height",
        "batch_size": "2.batch_size", "seed": "3.seed", "output_node": "5",
    }
    (tmp_path / "workflow.json").write_text(json.dumps(graph))
    return {
        "endpoints": {
            "gpu-a": {"adapter": "comfyui", "base_url": "http://comfy-a.invalid/comfy", "machine_id": "a"},
            "gpu-b": {"adapter": "comfyui", "base_url": "http://comfy-b.invalid", "machine_id": "b"},
            "chat": {"adapter": "ollama-chat", "base_url": "http://chat.invalid"},
        },
        "models": [
            {
                "id": name, "endpoint": name, "upstream_model": "artist", "quality": quality,
                "image_workflows": {
                    "generate": dict(bindings),
                    "edit": {**bindings, "images": ["4.image"], "mask": "6.image"},
                },
            }
            for name, quality in (("gpu-a", 0.9), ("gpu-b", 0.5))
        ] + [{"id": "chat", "endpoint": "chat", "upstream_model": "text", "quality": 1.0}],
    }, str(tmp_path / "router.toml")


def _gateway(image_config, handle):  # type: ignore[no-untyped-def]
    payload, path = image_config
    config = config_from_mapping(payload, source_path=path)
    adapters = AdapterRegistry()
    adapters.register("comfyui", comfyui.ComfyUIAdapter(transport=httpx.MockTransport(handle)))
    router = LLMRouter(config, adapters=adapters)
    gateway = RouterGateway(discovery=False)
    gateway._router = router
    return router, httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(gateway=gateway)), base_url="http://router")


def _history(count=1):  # type: ignore[no-untyped-def]
    return {"job": {"status": {"status_str": "success"}, "outputs": {
        "97": {"images": [{"filename": "preview.png", "type": "temp"}]},
        "5": {"images": [{"filename": f"test-{i}.png", "type": "output", "subfolder": "test"} for i in range(count)]},
    }}}


@pytest.fixture
def poll_only(monkeypatch):  # type: ignore[no-untyped-def]
    async def no_socket(*args):  # type: ignore[no-untyped-def]
        return None

    monkeypatch.setattr(comfyui.ComfyUIAdapter, "_open_socket", staticmethod(no_socket))
    monkeypatch.setattr(comfyui, "POLL_SECONDS", 0.001)


def test_generate_workflow_and_route_aliases(image_config, poll_only, monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.setenv("LLM_ROUTER_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("COMFY_KEY", "backend-key")
    image_config[0]["endpoints"]["gpu-a"]["auth"] = {"key_env": "COMFY_KEY", "scheme": "query"}
    calls = []
    polls = 0

    def handle(request):  # type: ignore[no-untyped-def]
        nonlocal polls
        assert request.url.host == "comfy-a.invalid"
        assert request.url.params["key"] == "backend-key"
        calls.append(request.url.path)
        if request.url.path == "/comfy/prompt":
            submitted = json.loads(request.content)
            assert submitted["client_id"]
            graph = submitted["prompt"]
            assert graph["1"]["inputs"]["text"] == "A bicycle"
            assert graph["2"]["inputs"] == {"width": 768, "height": 512, "batch_size": 2}
            assert isinstance(graph["3"]["inputs"]["seed"], int)
            return httpx.Response(200, json={"prompt_id": "job"})
        if request.url.path == "/comfy/history/job":
            polls += 1
            return httpx.Response(200, json={} if polls == 1 else _history(2))
        assert request.url.path == "/comfy/view"
        assert request.url.params["subfolder"] == "test"
        assert request.url.params["filename"] in {"test-0.png", "test-1.png"}
        return httpx.Response(200, content=PNG)

    async def run():  # type: ignore[no-untyped-def]
        router, client = _gateway(image_config, handle)
        async with client:
            headers = {"Authorization": "Bearer gateway-key", "X-LLM-Router-Session": "drawing"}
            body = {"model": "artist-ha", "prompt": "A bicycle", "size": "768x512", "n": 2, "output_format": "png"}
            assert (await client.post("/v1/images/generations", json=body)).status_code == 401
            response = await client.post("/v1/images/generations", json=body, headers=headers)
            assert response.status_code == 200, response.text
            assert [base64.b64decode(item["b64_json"]) for item in response.json()["data"]] == [PNG, PNG]
            assert response.json()["router"]["deployment"] == "gpu-a"
            assert router.runtime.session_deployment("image:named:drawing") == "gpu-a"
            assert router.config.models[0].image_workflows["generate"].nodes["1"]["inputs"]["text"] == "template"
            models = (await client.get("/v1/models", headers=headers)).json()["data"]
            assert {"auto:image", "artist-ha", "text-ha"} <= {model["id"] for model in models}
            tags = (await client.get("/api/tags", headers=headers)).json()["models"]
            assert "artist-ha" not in {model["name"] for model in tags}
            chat = await client.post("/v1/chat/completions", headers=headers, json={
                "model": "artist-ha", "messages": [{"role": "user", "content": "Hi"}],
            })
            assert chat.status_code == 400
        assert [candidate.model.id for candidate in router.route(QueryRequest.from_prompt("Hello")).candidates] == ["chat"]
        assert [deployment["id"] for deployment in fleet_listing(router, version="test")["deployments"]] == ["chat"]

    asyncio.run(run())
    assert calls == ["/comfy/prompt", "/comfy/history/job", "/comfy/history/job", "/comfy/view", "/comfy/view"]


@pytest.mark.parametrize("json_edit", [False, True])
def test_edit_uploads_images_to_the_selected_backend(image_config, poll_only, monkeypatch, json_edit):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("LLM_ROUTER_GATEWAY_API_KEY", raising=False)
    uploaded = []

    def handle(request):  # type: ignore[no-untyped-def]
        assert request.url.host == "comfy-b.invalid"
        if request.url.path == "/upload/image":
            content = request.read()
            assert PNG in content and b'name="image"' in content
            assert b'filename="llm-router-' in content
            assert b"unsafe-filename" not in content
            filename = f"input-{len(uploaded)}.png"
            uploaded.append(filename)
            return httpx.Response(200, json={"name": filename, "subfolder": "inputs", "type": "input"})
        if request.url.path == "/prompt":
            graph = json.loads(request.content)["prompt"]
            assert graph["1"]["inputs"]["text"] == "Add a basket"
            assert graph["6"]["inputs"]["image"] == "inputs/input-0.png"
            assert graph["4"]["inputs"]["image"] == "inputs/input-1.png"
            return httpx.Response(200, json={"prompt_id": "job"})
        if request.url.path == "/history/job":
            return httpx.Response(200, json=_history())
        return httpx.Response(200, content=PNG)

    async def run():  # type: ignore[no-untyped-def]
        router, client = _gateway(image_config, handle)
        async with client:
            if json_edit:
                router.runtime.remember_session("image:named:drawing", "gpu-b")
                reference = {"image_url": f"data:image/png;base64,{base64.b64encode(PNG).decode('ascii')}"}
                response = await client.post("/v1/images/edits", headers={"X-LLM-Router-Session": "drawing"}, json={
                    "prompt": "Add a basket", "images": [reference], "mask": reference,
                })
            else:
                response = await client.post("/v1/images/edits", data={
                    "model": "artist-b-nofailover", "prompt": "Add a basket", "response_format": "b64_json",
                }, files={"image[]": ("unsafe-filename.png", PNG), "mask": ("mask.png", PNG)})
            assert response.status_code == 200, response.text
            assert response.json()["router"]["deployment"] == "gpu-b"

    asyncio.run(run())


@pytest.mark.parametrize("failure,expected_status,expected_hosts", [
    ("connect", 200, ["comfy-a.invalid", "comfy-b.invalid"]),
    ("execution", 200, ["comfy-a.invalid", "comfy-b.invalid"]),
    ("timeout", 503, ["comfy-a.invalid"]),
])
def test_failover_only_when_job_is_known_not_to_be_running(
    image_config, poll_only, monkeypatch, failure, expected_status, expected_hosts,
):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("LLM_ROUTER_GATEWAY_API_KEY", raising=False)
    submissions = []

    def handle(request):  # type: ignore[no-untyped-def]
        if request.url.path.endswith("/prompt"):
            submissions.append(request.url.host)
            if request.url.host == "comfy-a.invalid":
                if failure == "connect":
                    raise httpx.ConnectError("offline")
                if failure == "timeout":
                    raise httpx.ReadTimeout("unknown job state")
            return httpx.Response(200, json={"prompt_id": "job"})
        if request.url.path.endswith("/history/job"):
            if request.url.host == "comfy-a.invalid":
                return httpx.Response(200, json={"job": {"status": {"status_str": "error"}}})
            return httpx.Response(200, json=_history())
        return httpx.Response(200, content=PNG)

    async def run():  # type: ignore[no-untyped-def]
        _, client = _gateway(image_config, handle)
        async with client:
            response = await client.post("/v1/images/generations", json={"prompt": "Draw a bicycle"})
            assert response.status_code == expected_status, response.text

    asyncio.run(run())
    assert submissions == expected_hosts


def test_timeout_removes_only_its_own_queued_job(image_config, poll_only, monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("LLM_ROUTER_GATEWAY_API_KEY", raising=False)
    image_config[0]["endpoints"]["gpu-a"]["timeout_seconds"] = 0.1
    deleted = []

    def handle(request):  # type: ignore[no-untyped-def]
        assert request.url.host == "comfy-a.invalid"
        if request.url.path == "/comfy/prompt":
            return httpx.Response(200, json={"prompt_id": "job"})
        if request.url.path == "/comfy/history/job":
            return httpx.Response(200, json={})
        assert request.url.path == "/comfy/queue"
        deleted.append(json.loads(request.content))
        return httpx.Response(200)

    async def run():  # type: ignore[no-untyped-def]
        router, client = _gateway(image_config, handle)
        async with client:
            response = await client.post("/v1/images/generations", json={"prompt": "Draw a bicycle"})
            assert response.status_code == 503
        assert router.runtime.state("gpu-a").active_requests == 0
        assert router.runtime.state("gpu-b").active_requests == 0

    asyncio.run(run())
    assert deleted == [{"delete": ["job"]}]


def test_socket_waits_for_its_own_job_and_health_does_not_run_workflows(image_config, monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("LLM_ROUTER_GATEWAY_API_KEY", raising=False)
    sessions = []
    frames = iter([
        b"preview", json.dumps({"type": "execution_success", "data": {"prompt_id": "other"}}),
        json.dumps({"type": "executing", "data": {"prompt_id": "job", "node": None}}),
    ])
    saw_completion = False

    class Socket:
        def __init__(self, uri, **kwargs):  # type: ignore[no-untyped-def]
            assert uri.startswith("ws://comfy-a.invalid/comfy/ws?clientId=")
            sessions.append(uri.split("=", 1)[1])

        async def __aenter__(self):  # type: ignore[no-untyped-def]
            return self

        async def __aexit__(self, *exc):  # type: ignore[no-untyped-def]
            return None

        async def recv(self):  # type: ignore[no-untyped-def]
            nonlocal saw_completion
            frame = next(frames)
            if isinstance(frame, str) and '"node": null' in frame:
                saw_completion = True
            return frame

    monkeypatch.setattr(comfyui, "_ComfySocket", Socket)

    def handle(request):  # type: ignore[no-untyped-def]
        if request.url.path.endswith("/system_stats"):
            return httpx.Response(200, json={"devices": []})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        if request.url.path.endswith("/prompt"):
            assert json.loads(request.content)["client_id"] == sessions[0]
            return httpx.Response(200, json={"prompt_id": "job"})
        if request.url.path.endswith("/history/job"):
            return httpx.Response(200, json=_history() if saw_completion else {})
        assert request.url.path.endswith("/view")
        return httpx.Response(200, content=PNG)

    async def run():  # type: ignore[no-untyped-def]
        router, client = _gateway(image_config, handle)
        async with client:
            assert await probe_endpoints(router.config, router.runtime, transport=httpx.MockTransport(handle)) == {
                "gpu-a": True, "gpu-b": True, "chat": True,
            }
            assert not sessions
            response = await client.post("/v1/images/generations", json={"prompt": "Draw a bicycle"})
            assert response.status_code == 200, response.text
            assert saw_completion

    asyncio.run(run())


def test_invalid_workflow_and_image_payload_are_rejected_before_submission(image_config, poll_only, monkeypatch):  # type: ignore[no-untyped-def]
    monkeypatch.delenv("LLM_ROUTER_GATEWAY_API_KEY", raising=False)
    config, path = image_config
    workflow = config["models"][0]["image_workflows"]["edit"]
    workflow["prompt"] = "1.missing"
    with pytest.raises(ConfigError, match="existing node input"):
        config_from_mapping(config, source_path=path)
    workflow["prompt"] = "1.text"

    def handle(request):  # type: ignore[no-untyped-def]
        pytest.fail(f"Invalid payload triggered an upstream request: {request.url.path}")

    async def run():  # type: ignore[no-untyped-def]
        _, client = _gateway(image_config, handle)
        async with client:
            for fields in ({"n": 0}, {"size": "4500x512"}, {"stream": True}):
                response = await client.post("/v1/images/generations", json={"prompt": "A bicycle", **fields})
                assert response.status_code == 400
            response = await client.post("/v1/images/edits", data={"prompt": "A basket"}, files={"image": ("bad.png", b"bad")})
            assert response.status_code == 400
            response = await client.post("/v1/images/edits", json={
                "prompt": "A basket", "images": [{"image_url": "http://unused.invalid/input.png"}],
            })
            assert response.status_code == 400

    asyncio.run(run())
