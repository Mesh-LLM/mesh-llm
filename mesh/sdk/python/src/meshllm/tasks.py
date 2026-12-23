"""Typed requests for in-process Mesh inference tasks."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

from ._binding import native

if TYPE_CHECKING:
    from ._generated.mesh_ffi import TaskResponseNative as TaskResponse


class TaskRouting(str, Enum):
    LOCAL_FIRST = "local_first"
    LOCAL_ONLY = "local_only"


class TaskErrorKind(str, Enum):
    INVALID_REQUEST = "invalid_request"
    UNSUPPORTED = "unsupported"
    MODEL_UNAVAILABLE = "model_unavailable"
    CAPACITY = "capacity"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    BACKEND = "backend"
    SCHEMA_VIOLATION = "schema_violation"


class TaskError(RuntimeError):
    def __init__(
        self, kind: TaskErrorKind, model: str | None, operations: Sequence[str], message: str
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.model = model
        self.operations = tuple(operations)


@dataclass(frozen=True)
class TaskUpload:
    data: bytes
    filename: str = ""
    content_type: str | None = None

    def _native(self, binding: Any) -> object:
        return binding.TaskUploadNative(
            bytes=self.data, filename=self.filename, content_type=self.content_type
        )


def _text_items(value: Sequence[str], field: str) -> list[str]:
    if isinstance(value, (str, bytes)):
        raise TaskError(TaskErrorKind.INVALID_REQUEST, None, (), f"{field} must be a sequence of strings")
    items = list(value)
    if any(not isinstance(item, str) for item in items):
        raise TaskError(TaskErrorKind.INVALID_REQUEST, None, (), f"{field} must be a sequence of strings")
    return items


class TaskRequest:
    """Create a typed request with one of its workload-specific constructors."""

    def __init__(self, operation: str, **fields: Any) -> None:
        self._operation = operation
        self._fields = fields

    def _native(self, binding: Any) -> object:
        variant = getattr(binding.TaskRequestNative, self._operation)
        return variant(**{
            key: value._native(binding) if isinstance(value, TaskUpload) else value
            for key, value in self._fields.items()
        })

    @classmethod
    def embed(cls, input: Sequence[str]) -> TaskRequest:
        return cls("EMBED", input=_text_items(input, "input"))

    @classmethod
    def rerank(cls, query: str, documents: Sequence[str], *, top_n: int | None = None) -> TaskRequest:
        return cls("RERANK", query=query, documents=_text_items(documents, "documents"), top_n=top_n)

    @classmethod
    def synthesize(
        cls, input: str, *, voice: str = "alloy", response_format: str | None = None,
        speed: float | None = None,
    ) -> TaskRequest:
        return cls("SYNTHESIZE", input=input, voice=voice, response_format=response_format, speed=speed)

    @classmethod
    def decide(
        cls, input: str, schema: dict[str, Any], *, steps: int | None = None,
        samples: int | None = None, think: int | None = None,
    ) -> TaskRequest:
        return cls("DECIDE", input=input, schema_json=json.dumps(schema), steps=steps, samples=samples, think=think)

    @classmethod
    def transcribe(cls, audio: TaskUpload, *, language: str | None = None) -> TaskRequest:
        return cls("TRANSCRIBE", audio=audio, language=language)

    @classmethod
    def ocr(cls, document: TaskUpload, *, pages: str | None = None, max_pages: int | None = None) -> TaskRequest:
        return cls("OCR", document=document, pages=pages, max_pages=max_pages)

    @classmethod
    def image_similarity(cls, image: TaskUpload, labels: Sequence[str], *, top_k: int | None = None) -> TaskRequest:
        return cls("IMAGE_SIMILARITY", image=image, labels=_text_items(labels, "labels"), top_k=top_k)

    @classmethod
    def depth(cls, image: TaskUpload, *, output_resolution: str | None = None, preview: bool = False) -> TaskRequest:
        return cls("DEPTH", image=image, output_resolution=output_resolution, preview=preview)

    @classmethod
    def classify(cls, image: TaskUpload, *, top_k: int | None = None) -> TaskRequest:
        return cls("CLASSIFY", image=image, top_k=top_k)


def __getattr__(name: str) -> object:
    if name == "TaskResponse":
        return native().TaskResponseNative
    raise AttributeError(name)


async def _run_task(handle: Any, model: str, request: TaskRequest, routing: TaskRouting) -> TaskResponse:
    binding = native()
    cancellation = binding.TaskCancellationNative()
    try:
        return await handle.run_task_native(
            model, request._native(binding), getattr(binding.TaskRoutingNative, routing.name), cancellation
        )
    except asyncio.CancelledError:
        cancellation.cancel()
        raise
    except binding.TaskErrorNative.Failed as error:
        raise TaskError(
            TaskErrorKind[error.kind.name], error.model, error.operations, error.detail,
        ) from error
    except (OverflowError, TypeError, ValueError) as error:
        raise TaskError(TaskErrorKind.INVALID_REQUEST, model, (), str(error)) from error
