import asyncio
import json

import httpx
import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.asyncio.server import serve

from llm_router import protocol_http
from llm_router.aliases import build_aliases
from llm_router.config import config_from_mapping
from llm_router.gateway import RouterGateway, create_app
from llm_router.peers import fleet_listing
from llm_router.router import LLMRouter
from llm_router.schema import QueryRequest
from llm_router.wyoming_gateway import WyomingGateway, encoded_event, receive_frame


class Gateway(RouterGateway):
    def __init__(self, router):
        self._router = router
        self.in_flight = 0

    async def start(self):
        pass

    async def stop(self):
        pass


def deployment(name, adapter, *, address=None, upstream=None, operations=(), priority=0, key=None):
    endpoint = {"adapter": adapter, "base_url": address or f"https://{name}.example/v1", "timeout_seconds": 2}
    endpoint["auth"] = {"key_env": key} if key else {"scheme": "none"}
    model = {"id": name, "endpoint": name, "upstream_model": upstream or name, "priority": priority}
    if operations:
        model["capabilities"] = dict.fromkeys(operations, 1.0)
    return name, endpoint, model


def make_router(*deployments):
    return LLMRouter(config_from_mapping({
        "router": {"default_strategy": "priority"},
        "endpoints": {name: endpoint for name, endpoint, _ in deployments},
        "models": [model for _, _, model in deployments],
    }))


def mock_upstreams(monkeypatch, handler):
    client = httpx.AsyncClient

    def create(**kwargs):
        return client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(protocol_http.httpx, "AsyncClient", create)


def test_audio_routes_rewrite_models_and_fail_over_without_leaking_the_gateway_key(monkeypatch):
    monkeypatch.setenv("LLM_ROUTER_GATEWAY_API_KEY", "gateway-key")
    monkeypatch.setenv("TEST_AUDIO_KEY", "upstream-key")
    router = make_router(
        deployment("first", "openai-audio", upstream="asr-first", operations=("transcription",), priority=10),
        deployment("second", "openai-audio", upstream="asr-second", operations=("transcription", "audio_translation", "speech"), key="TEST_AUDIO_KEY"),
    )
    requests = []

    def upstream(request):
        requests.append(request)
        if request.url.host == "first.example":
            return httpx.Response(429)
        assert request.headers["authorization"] == "Bearer upstream-key"
        assert request.headers["x-llm-router-hops"] == "1"
        if request.url.path.endswith("/speech"):
            assert json.loads(request.content) == {"input": "Hello", "model": "asr-second", "voice": "alloy"}
            return httpx.Response(200, content=b"audio", headers={"Content-Type": "audio/mpeg"})
        assert b"asr-second" in request.content and b"wave data" in request.content
        assert b"auto" not in request.content and b"name=\"file\"" in request.content
        return httpx.Response(200, json={"text": "Hello"})

    mock_upstreams(monkeypatch, upstream)
    gateway = Gateway(router)
    client = TestClient(create_app(gateway=gateway))
    assert client.post("/v1/audio/transcriptions").status_code == 401
    assert not requests
    auth = {"Authorization": "Bearer gateway-key"}
    for action in ("transcriptions", "translations"):
        response = client.post(f"/v1/audio/{action}", data={"model": "auto"}, files={"file": ("test.wav", b"wave data")}, headers=auth)
        assert response.json() == {"text": "Hello"}
        assert response.headers["x-llm-router-deployment"] == "second"
    speech = client.post("/v1/audio/speech", json={"input": "Hello", "voice": "alloy"}, headers=auth)
    assert speech.content == b"audio" and speech.headers["content-type"] == "audio/mpeg"
    assert [row.url.path for row in requests] == [
        "/v1/audio/transcriptions", "/v1/audio/transcriptions", "/v1/audio/translations", "/v1/audio/speech",
    ]
    assert router.runtime.state("first").failures == 1
    assert router.runtime.state("second").successes == 3
    assert gateway.in_flight == 0


def test_translation_routes_preserve_native_features_and_convert_plain_text(monkeypatch):
    router = make_router(
        deployment("google", "google-translate", address="https://google.example", priority=10, key="TEST_GOOGLE_KEY"),
        deployment("deepl", "deepl", address="https://deepl.example", key="TEST_DEEPL_KEY"),
    )
    monkeypatch.setenv("TEST_GOOGLE_KEY", "google-secret")
    monkeypatch.setenv("TEST_DEEPL_KEY", "deepl-secret")
    monkeypatch.setenv("LLM_ROUTER_GATEWAY_API_KEY", "gateway-secret")
    requests: list[httpx.Request] = []

    def upstream(request):
        requests.append(request)
        if request.url.host == "deepl.example":
            assert request.headers["authorization"] == "DeepL-Auth-Key deepl-secret"
            return httpx.Response(200, json={"translations": [{"text": "Bonjour", "detected_source_language": "EN"}]})
        assert request.url.params["key"] == "google-secret"
        return httpx.Response(200, json={"data": {"translations": [{"translatedText": "Bonjour", "detectedSourceLanguage": "en"}]}})

    mock_upstreams(monkeypatch, upstream)
    client = TestClient(create_app(gateway=Gateway(router)))
    auth = {"Authorization": "DeepL-Auth-Key gateway-secret"}
    basic = {"text": ["Hello"], "target_lang": "FR"}
    assert client.post("/v2/translate", json=basic, headers=auth).json() == {
        "translations": [{"text": "Bonjour", "detected_source_language": "EN"}],
    }
    assert json.loads(requests[-1].content) == {"q": ["Hello"], "target": "fr", "format": "text"}
    native = client.post("/v2/translate", json={**basic, "glossary_id": "my-glossary"}, headers=auth)
    assert native.headers["x-llm-router-deployment"] == "deepl"
    assert json.loads(requests[-1].content)["glossary_id"] == "my-glossary"
    back = client.post("/language/translate/v2", json={"q": "Hello", "target": "fr", "format": "text"}, headers={
        "x-goog-api-key": "gateway-secret", "X-LLM-Router-Model": "deployment:deepl",
    })
    assert back.json() == {"data": {"translations": [{"translatedText": "Bonjour", "detectedSourceLanguage": "en"}]}}
    query_only = client.post("/language/translate/v2", params={"q": "Hello", "target": "fr"}, headers={"x-goog-api-key": "gateway-secret"})
    assert query_only.status_code == 200
    assert json.loads(requests[-1].content) == {"q": ["Hello"], "target": "fr"}


def test_gemini_native_route_preserves_parts_and_streams_upstream_sse(monkeypatch):
    router = make_router(deployment("gemini", "gemini-generate", address="https://gemini.example/v1beta", upstream="gemini-backend"))
    body = {"contents": [{"parts": [{"text": "Describe this"}, {"inlineData": {"mimeType": "image/png", "data": "AA=="}}]}]}

    def upstream(request):
        assert request.url.path == "/v1beta/models/gemini-backend:streamGenerateContent"
        assert dict(request.url.params) == {"alt": "sse"}
        assert json.loads(request.content) == body
        return httpx.Response(200, content=b'data: {"candidates":[]}\n\n', headers={"Content-Type": "text/event-stream"})

    mock_upstreams(monkeypatch, upstream)
    result = TestClient(create_app(gateway=Gateway(router))).post("/v1beta/models/auto:streamGenerateContent", json=body)
    assert result.headers["content-type"] == "text/event-stream"
    assert result.content == b'data: {"candidates":[]}\n\n'


def test_webrtc_routes_sdp_and_translation_secrets(monkeypatch):
    router = make_router(deployment("voice", "openai-realtime", upstream="realtime-model", operations=("realtime", "realtime_translation")))
    requests = []

    def upstream(request):
        requests.append(request)
        if request.url.path.endswith("client_secrets"):
            session = json.loads(request.content)["session"]
            assert session == {"model": "realtime-model", "audio": {"output": {"language": "es"}}}
            return httpx.Response(200, json={"value": "temporary"})
        if request.url.path.endswith("translations/calls"):
            assert request.headers["authorization"] == "Bearer temporary"
            assert request.content == b"sdp-offer"
        else:
            assert "multipart/form-data" in request.headers["content-type"]
            assert b"sdp-offer" in request.content and b'"model": "realtime-model"' in request.content
        return httpx.Response(201, content=b"sdp-answer", headers={"Content-Type": "application/sdp", "Location": "/v1/realtime/calls/rtc_1"})

    mock_upstreams(monkeypatch, upstream)
    client = TestClient(create_app(gateway=Gateway(router)))
    assert client.post("/v1/realtime/translations/client_secrets", json={}).status_code == 401
    response = client.post("/v1/realtime/calls", content="sdp-offer", headers={"Content-Type": "application/sdp"})
    assert (response.status_code, response.text) == (201, "sdp-answer")
    assert response.headers["location"] == "/v1/realtime/calls/rtc_1"
    translated = client.post("/v1/realtime/translations/calls?target_language=es", content="sdp-offer", headers={"Content-Type": "application/sdp"})
    assert (translated.status_code, translated.text) == (201, "sdp-answer")
    assert len(requests) == 3


def test_dedicated_protocol_deployments_do_not_leak_into_chat_or_peer_candidates(monkeypatch):
    router = make_router(
        deployment("voice", "openai-realtime", operations=("realtime",), priority=10),
        deployment("chat", "ollama-chat"),
    )
    monkeypatch.setattr("llm_router.peers.instance_id", lambda: "test-router-instance")
    assert [c.model.id for c in router.route(QueryRequest.from_prompt("Hello")).candidates] == ["chat"]
    assert "voice-ha" not in build_aliases(router.config)
    assert [row["id"] for row in fleet_listing(router, version="test")["deployments"]] == ["chat"]


@pytest.mark.parametrize("style", ["openai", "gemini", "transcription"])
def test_voice_websocket_rewrites_setup_then_relays_bidirectionally(monkeypatch, style):
    monkeypatch.setenv("LLM_ROUTER_GATEWAY_API_KEY", "gateway-key")
    gemini = style == "gemini"
    transcription = style == "transcription"
    adapter = "gemini-live" if gemini else "openai-realtime"
    path = "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent" if gemini else "/v1/realtime?model=auto"
    if transcription:
        path += "&intent=transcription"

    async def upstream(websocket):
        assert "gateway-key" not in str(websocket.request.headers)
        if gemini:
            assert json.loads(await websocket.recv())["setup"]["model"] == "models/voice-model"
            await websocket.send(json.dumps({"setupComplete": {}}).encode())
        else:
            expected_query = "intent=transcription" if transcription else "model=voice-model"
            assert websocket.request.path == f"/v1/realtime?{expected_query}"
            await websocket.send('{"type":"session.created"}')
        if transcription:
            settings = json.loads(await websocket.recv())
            assert settings["session"]["audio"]["input"]["transcription"]["model"] == "voice-model"
        else:
            assert await websocket.recv() == b"client audio"
        await websocket.send(b"voice answer")

    async def exercise():
        async with serve(upstream, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            operations = () if gemini else ("realtime_transcription",) if transcription else ("realtime",)
            router = make_router(deployment("voice", adapter, address=f"http://127.0.0.1:{port}{'' if gemini else '/v1'}", upstream="voice-model", operations=operations))

            def client_flow():
                client = TestClient(create_app(gateway=Gateway(router)))
                with pytest.raises(WebSocketDisconnect) as denied, client.websocket_connect(path):
                    pass
                assert denied.value.code == 1008
                with client.websocket_connect(path, headers={"Authorization": "Bearer gateway-key"}) as socket:
                    if gemini:
                        socket.send_json({"setup": {"model": "models/auto"}})
                        assert socket.receive_json(mode="binary") == {"setupComplete": {}}
                    else:
                        assert socket.receive_json() == {"type": "session.created"}
                    if transcription:
                        socket.send_json({"type": "session.update", "session": {"audio": {"input": {"transcription": {"model": "auto"}}}}})
                    else:
                        socket.send_bytes(b"client audio")
                    assert socket.receive_bytes() == b"voice answer"
                    assert socket.receive() == {"type": "websocket.close", "code": 1000, "reason": ""}

            await asyncio.wait_for(asyncio.to_thread(client_flow), 5)
            assert router.runtime.state("voice").active_requests == 0

    asyncio.run(exercise())


def test_wyoming_describe_and_speech_route_over_tcp(monkeypatch):
    async def backend(reader, writer):
        request = await receive_frame(reader, 2)
        if request.kind == "describe":
            writer.write(encoded_event("info", {"tts": [{"name": "piper"}]}))
        else:
            assert request.kind == "synthesize" and request.data["text"] == "Hello"
            payload = b"\x01\x02"
            writer.write(b'{"type":"audio-chunk","payload_length":2}\n' + payload)
            writer.write(encoded_event("audio-stop"))
        await writer.drain()
        writer.close()
        await writer.wait_closed()

    async def exercise():
        monkeypatch.setenv("LLM_ROUTER_WYOMING_PORT", "0")
        async with await asyncio.start_server(backend, "127.0.0.1", 0) as upstream:
            port = upstream.sockets[0].getsockname()[1]
            router = make_router(deployment("speech", "wyoming", address=f"tcp://127.0.0.1:{port}", upstream="piper", operations=("wyoming_tts",)))
            gateway = Gateway(router)
            wyoming = WyomingGateway(gateway)
            await wyoming.start()
            try:
                listen_port = wyoming.server.sockets[0].getsockname()[1]
                reader, writer = await asyncio.open_connection("127.0.0.1", listen_port)
                writer.write(encoded_event("describe"))
                await writer.drain()
                assert (await receive_frame(reader, 2)).data["tts"] == [{"name": "piper"}]
                writer.write(encoded_event("synthesize", {"text": "Hello"}))
                await writer.drain()
                assert (await receive_frame(reader, 2)).wire.endswith(b"\x01\x02")
                assert (await receive_frame(reader, 2)).kind == "audio-stop"
                assert await asyncio.wait_for(reader.read(), 2) == b""
                writer.close()
                await writer.wait_closed()
            finally:
                await wyoming.close()
            assert gateway.in_flight == 0
            assert router.runtime.state("speech").successes == 1

    asyncio.run(exercise())
