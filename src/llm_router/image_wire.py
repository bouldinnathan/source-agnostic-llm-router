"""OpenAI-compatible HTTP request and response formats for image workflows."""

from __future__ import annotations

import base64
import binascii
import json
import re
import time
from typing import Any, Mapping

from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException
from starlette.formparsers import MultiPartException
from starlette.requests import Request
from starlette.types import Message

from .errors import RequestError
from .images import MAX_IMAGE_BODY_BYTES, MAX_IMAGE_BYTES, MAX_IMAGE_COUNT, ImageJob, image_format
from .schema import RoutedCompletion, whole_number

IMAGE_AUTO_MODEL = "auto:image"


async def image_query_fields(request: Request, *, edit: bool) -> tuple[str, str, ImageJob]:
    multipart = request.headers.get("content-type", "").split(";", 1)[0].strip().lower() == "multipart/form-data"
    received = 0

    async def receive() -> Message:
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > MAX_IMAGE_BODY_BYTES:
            if multipart:
                # The multipart parser closes any already-open uploads on this error.
                raise MultiPartException("Image request exceeds the body size limit")
            raise RequestError("Image request exceeds the body size limit")
        return message

    bounded_request = Request(request.scope, receive)
    if edit and multipart:
        try:
            async with bounded_request.form(max_files=MAX_IMAGE_COUNT + 1, max_fields=32) as form:
                model, prompt, options = _fields(form)
                references = [value for key, value in form.multi_items() if key in {"image", "image[]", "images[]"}]
                if not 1 <= len(references) <= MAX_IMAGE_COUNT or len(form.getlist("mask")) > 1:
                    raise RequestError("An edit requires one to ten images and allows one mask")
                images = tuple([await _uploaded_image(value) for value in references])
                mask = await _uploaded_image(form["mask"], mask=True) if "mask" in form else None
        except (HTTPException, MultiPartException) as exc:
            raise RequestError(str(exc.detail if isinstance(exc, HTTPException) else exc.message)) from exc
    else:
        try:
            body = await bounded_request.json()
        except (ValueError, UnicodeError) as exc:
            raise RequestError("Image request body must be valid JSON") from exc
        if not isinstance(body, Mapping):
            raise RequestError("Image request body must be a JSON object")
        model, prompt, options = _fields(body)
        images = ()
        mask = None
        if edit:
            references = body.get("images")
            if not isinstance(references, list) or not 1 <= len(references) <= MAX_IMAGE_COUNT:
                raise RequestError("An edit requires an images array with one to ten data URLs")
            images = tuple(_inline_image(value) for value in references)
            if body.get("mask") is not None:
                mask = _inline_image(body["mask"], mask=True)
        elif any(body.get(key) is not None for key in ("image", "images", "mask")):
            raise RequestError("Use /v1/images/edits for image or mask inputs")
    return model, prompt, ImageJob(**options, images=images, mask=mask)


def _fields(body: Mapping[str, Any]) -> tuple[str, str, dict[str, Any]]:
    model = body.get("model", IMAGE_AUTO_MODEL)
    if not isinstance(model, str) or not 0 < len(model) <= 160 or not model.isprintable():
        raise RequestError("model must be a short printable model name")
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 32_000:
        raise RequestError("prompt must be non-empty text of at most 32000 characters")
    count = whole_number("n", body.get("n", 1))
    if count is None or not 1 <= count <= MAX_IMAGE_COUNT:
        raise RequestError("n must be between 1 and 10")
    size = body.get("size")
    dimensions = None
    if size not in (None, "auto"):
        if not isinstance(size, str) or not re.fullmatch(r"[1-9][0-9]{0,3}x[1-9][0-9]{0,3}", size):
            raise RequestError("size must be auto or WIDTHxHEIGHT")
        width, height = map(int, size.split("x"))
        if max(width, height) > 4096:
            raise RequestError("Image width and height must be at most 4096 pixels")
        dimensions = (width, height)
    output_format = body.get("output_format")
    if output_format not in (None, "png", "jpeg", "webp"):
        raise RequestError("output_format must be png, jpeg, or webp")
    for key, allowed in {
        "response_format": (None, "b64_json"),
        "stream": (None, False, "false"),
        "partial_images": (None, 0, "0"),
        "background": (None, "auto"),
        "quality": (None, "auto", "standard"),
        "input_fidelity": (None,),
        "output_compression": (None,),
        "moderation": (None,),
        "style": (None,),
    }.items():
        if body.get(key) not in allowed:
            raise RequestError(f"{key} is not supported for ComfyUI image workflows")
    return model, prompt, {"size": dimensions, "count": count, "output_format": output_format}


async def _uploaded_image(value: Any, *, mask: bool = False) -> bytes:
    if not isinstance(value, UploadFile):
        raise RequestError("Image and mask inputs must be uploaded files")
    return _validate_image(await value.read(MAX_IMAGE_BYTES + 1), mask=mask)


def _inline_image(value: Any, *, mask: bool = False) -> bytes:
    url = value.get("image_url") if isinstance(value, Mapping) else None
    if not isinstance(url, str):
        raise RequestError("Expected an image_url with a base64 image data URL")
    prefix, separator, encoded = url.partition(",")
    if not separator or prefix not in {"data:image/png;base64", "data:image/jpeg;base64", "data:image/webp;base64"}:
        raise RequestError("Expected a PNG, JPEG, or WebP base64 image data URL")
    if len(encoded) > 4 * ((MAX_IMAGE_BYTES + 2) // 3):
        raise RequestError("An image exceeds the 16 MiB upload limit")
    try:
        return _validate_image(base64.b64decode(encoded, validate=True), mask=mask)
    except (binascii.Error, ValueError) as exc:
        raise RequestError("Invalid base64 image data") from exc


def _validate_image(value: bytes, *, mask: bool) -> bytes:
    if len(value) > MAX_IMAGE_BYTES:
        raise RequestError("An image exceeds the 16 MiB upload limit")
    file_format = image_format(value)
    if mask and file_format != "png":
        raise RequestError("A mask must be a PNG image")
    if file_format is None:
        raise RequestError("Image inputs must be PNG, JPEG, or WebP")
    return value


def image_completion(completion: RoutedCompletion) -> dict[str, Any]:
    return {
        "created": int(time.time()),
        "data": [{"b64_json": base64.b64encode(image).decode("ascii")} for image in completion.images],
        "router": completion.routing_block(),
    }
