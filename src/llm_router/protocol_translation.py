"""Translate between the DeepL and Google Cloud Translation v2 wire formats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.routing import Route

from .errors import RequestError, UpstreamError
from .protocol_http import MIB, NativeCall, TRANSLATORS, bounded_request, dispatch, object_json, protocol_error
from .protocol_routing import gateway_authorized
from .schema import EndpointConfig, ModelConfig


@dataclass(slots=True)
class TextTranslation:
    adapter: str
    body: dict[str, Any]
    texts: list[str]
    source: str | None
    target: str
    portable: bool

    @classmethod
    def parse(cls, body: dict[str, Any], adapter: str) -> TextTranslation:
        if adapter == "deepl":
            texts, source, target = body.get("text"), body.get("source_lang"), body.get("target_lang")
            portable = not (body.keys() - {"text", "source_lang", "target_lang"})
        else:
            texts, source, target = body.get("q"), body.get("source"), body.get("target")
            if isinstance(texts, str):
                texts = [texts]
            portable = body.get("format") == "text" and not (body.keys() - {"q", "source", "target", "format"})
        if not isinstance(texts, list) or not 1 <= len(texts) <= 128 or not all(isinstance(text, str) for text in texts):
            raise RequestError("Supply one to 128 text strings to translate")
        if not isinstance(target, str) or not target.strip() or (source is not None and not isinstance(source, str)):
            raise RequestError("A target language is required; the source language is optional")
        # DeepL accepts no more than 50 texts in one request.
        return cls(adapter, body, texts, source, target, portable and len(texts) <= 50)

    def upstream(self, model: ModelConfig, endpoint: EndpointConfig) -> NativeCall:
        path = "/v2/translate" if endpoint.adapter == "deepl" else "/language/translate/v2"
        if endpoint.adapter == self.adapter:
            return NativeCall(path, self.body)
        if endpoint.adapter == "deepl":
            payload: dict[str, Any] = {"text": self.texts, "target_lang": self.target.upper()}
            if self.source:
                payload["source_lang"] = self.source.upper()
        else:
            payload = {"q": self.texts, "target": self.target.lower(), "format": "text"}
            if self.source:
                payload["source"] = self.source.lower()
        return NativeCall(path, payload)

    def downstream(self, content: bytes, endpoint: EndpointConfig) -> dict[str, Any]:
        try:
            payload = object_json(content)
            rows = payload["translations"] if endpoint.adapter == "deepl" else payload["data"]["translations"]
            name = "text" if endpoint.adapter == "deepl" else "translatedText"
            if not isinstance(rows, list) or len(rows) != len(self.texts) or not all(
                isinstance(row, dict) and isinstance(row.get(name), str) for row in rows
            ):
                raise TypeError
        except (RequestError, KeyError, TypeError):
            raise UpstreamError("Invalid translation response") from None
        if endpoint.adapter == self.adapter:
            return payload
        converted = []
        for row in rows:
            if self.adapter == "deepl":
                item = {"text": row["translatedText"]}
                source = row.get("detectedSourceLanguage") or self.source
                if isinstance(source, str):
                    item["detected_source_language"] = source.upper()
            else:
                item = {"translatedText": row["text"]}
                source = row.get("detected_source_language")
                if isinstance(source, str) and not self.source:
                    item["detectedSourceLanguage"] = source.lower()
            converted.append(item)
        return {"translations": converted} if self.adapter == "deepl" else {"data": {"translations": converted}}


async def translate(request: Request) -> Response:
    adapter = "google-translate" if request.url.path.endswith("/language/translate/v2") else "deepl"
    dialect = "deepl" if adapter == "deepl" else "google"
    if not gateway_authorized(request, dialect):
        return protocol_error("Invalid or missing gateway API key", 401, dialect)
    try:
        raw = await bounded_request(request, MIB).body()
        fields = {}
        if adapter == "google-translate":
            # Google's REST method also accepts its translation fields in the query string.
            fields = {key: request.query_params[key] for key in ("source", "target", "format", "model") if key in request.query_params}
            if "q" in request.query_params:
                fields["q"] = request.query_params.getlist("q")
        if raw:
            fields.update(object_json(raw))
        translation = TextTranslation.parse(fields, adapter)
    except (RequestError, ClientDisconnect) as exc:
        return protocol_error(str(exc) or "Translation request interrupted", 400, dialect)
    return await dispatch(
        request, "text_translation", TRANSLATORS if translation.portable else {adapter}, None,
        translation.upstream, dialect=dialect, convert=translation.downstream,
    )


TRANSLATION_ROUTES = [
    Route("/v2/translate", translate, methods=["POST"]),
    Route("/language/translate/v2", translate, methods=["POST"]),
]
