"""Server-Sent Events (SSE) formatting helpers (Section 6, 12J)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import suppress
from typing import Any


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Format a single SSE frame."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


async def stream_from_queue(
    queue: asyncio.Queue[dict[str, Any] | None],
    *,
    producer_task: asyncio.Task[Any] | None = None,
) -> AsyncIterator[str]:
    """Yield SSE frames from a queue and cancel producer_task on client disconnect."""
    try:
        while True:
            item = await queue.get()
            if item is None:
                break
            yield format_sse(item["event"], item["data"])
    finally:
        if producer_task is not None and not producer_task.done():
            producer_task.cancel()
            with suppress(BaseException):
                await producer_task
