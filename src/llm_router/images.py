"""Image requests and operator-configured ComfyUI workflow bindings."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .errors import ConfigError

COMFYUI_ADAPTER = "comfyui"
MAX_IMAGE_BYTES = 16 * 1024 * 1024
MAX_IMAGE_BODY_BYTES = 32 * 1024 * 1024
MAX_IMAGE_COUNT = 10


def image_format(data: bytes | bytearray) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    return None


@dataclass(frozen=True, slots=True)
class ImageJob:
    size: tuple[int, int] | None = None
    count: int = 1
    output_format: str | None = None
    images: tuple[bytes, ...] = ()
    mask: bytes | None = None

    @property
    def operation(self) -> str:
        return "edit" if self.images else "generate"


Binding = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ImageWorkflow:
    nodes: dict[str, Any]
    bindings: Mapping[str, Binding]
    images: tuple[Binding, ...] = ()
    output_node: str | None = None

    def exclusion(self, job: ImageJob) -> str | None:
        if len(job.images) > len(self.images):
            return "workflow has too few image inputs"
        if job.mask is not None and "mask" not in self.bindings:
            return "workflow has no mask input"
        if job.size is not None and not {"width", "height"} <= self.bindings.keys():
            return "workflow has a fixed output size"
        if job.count > 1 and "batch_size" not in self.bindings:
            return "workflow has no batch size input"
        return None


def load_image_workflows(value: Any, *, directory: Path, location: str) -> dict[str, ImageWorkflow]:
    if not isinstance(value, Mapping) or not value or set(value) - {"generate", "edit"}:
        raise ConfigError(f"{location} must define a generate or edit workflow")
    return {
        operation: _load_workflow(raw, directory, f"{location}.{operation}", edit=operation == "edit")
        for operation, raw in value.items()
    }


def _load_workflow(raw: Any, directory: Path, location: str, *, edit: bool) -> ImageWorkflow:
    fields = {"prompt", "width", "height", "seed", "batch_size"}
    if edit:
        fields.add("mask")
    extra = {"file", "output_node", "images"} if edit else {"file", "output_node"}
    if not isinstance(raw, Mapping) or set(raw) - fields - extra:
        raise ConfigError(f"{location} contains unsupported workflow options")
    file = raw.get("file")
    if not isinstance(file, str) or not file.strip():
        raise ConfigError(f"{location}.file must name an API-format ComfyUI workflow")
    try:
        nodes = json.loads((directory / file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Could not read the workflow at {location}.file: {exc}") from exc
    if not isinstance(nodes, dict) or not nodes or not all(
        isinstance(node, dict) and isinstance(node.get("class_type"), str)
        and isinstance(node.get("inputs"), dict) for node in nodes.values()
    ):
        raise ConfigError(f"{location}.file must contain a ComfyUI Export (API) graph")

    def binding(value: Any, field: str) -> Binding:
        node_id, separator, key = value.partition(".") if isinstance(value, str) else ("", "", "")
        if not separator or node_id not in nodes or key not in nodes[node_id]["inputs"]:
            raise ConfigError(f"{location}.{field} must reference an existing node input as node_id.input_name")
        return node_id, key

    bindings = {field: binding(raw[field], field) for field in sorted(fields & raw.keys())}
    if "prompt" not in bindings or ("width" in bindings) != ("height" in bindings):
        raise ConfigError(f"{location} requires prompt and must bind width and height together")
    image_bindings: tuple[Binding, ...] = ()
    if edit:
        images = raw.get("images")
        if not isinstance(images, list) or not 1 <= len(images) <= MAX_IMAGE_COUNT:
            raise ConfigError(f"{location}.images must be a non-empty array of image input bindings")
        image_bindings = tuple(binding(item, "images") for item in images)
    targets = (*bindings.values(), *image_bindings)
    if len(set(targets)) != len(targets):
        raise ConfigError(f"{location} binds the same node input more than once")
    output_node = raw.get("output_node")
    if output_node is not None and (not isinstance(output_node, str) or output_node not in nodes):
        raise ConfigError(f"{location}.output_node must name an existing node")
    return ImageWorkflow(nodes, bindings, image_bindings, output_node)
