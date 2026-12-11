"""Streaming utilities for inference."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any, AsyncGenerator, Dict, Generator, List, Optional


@dataclass
class StreamChunk:
    """A single chunk of streamed output."""
    text: str
    token_id: Optional[int] = None
    is_final: bool = False
    finish_reason: Optional[str] = None
    usage: Optional[Dict[str, int]] = None


class StreamingResponse:
    """Manages streaming response generation."""

    def __init__(self, engine, prompt: str, config):
        self.engine = engine
        self.prompt = prompt
        self.config = config
        self._cancelled = False
        self._generated_tokens: List[str] = []
        self._total_tokens = 0

    def cancel(self):
        """Cancel the generation."""
        self._cancelled = True

    def __iter__(self) -> Generator[StreamChunk, None, None]:
        """Synchronous iteration."""
        for chunk in self.engine.stream_generate(self.prompt, self.config):
            if self._cancelled:
                yield StreamChunk(
                    text="",
                    is_final=True,
                    finish_reason="cancelled",
                )
                return

            self._generated_tokens.append(chunk)
            self._total_tokens += 1

            yield StreamChunk(text=chunk)

        # Final chunk
        yield StreamChunk(
            text="",
            is_final=True,
            finish_reason="stop",
            usage={"completion_tokens": self._total_tokens},
        )

    async def __aiter__(self) -> AsyncGenerator[StreamChunk, None]:
        """Asynchronous iteration."""
        def sync_gen():
            for chunk in self:
                yield chunk

        # This is a simplified async wrapper
        # In production, you'd use proper async generation
        for chunk in sync_gen():
            yield chunk
            await asyncio.sleep(0)  # Yield control


def format_sse_chunk(chunk: StreamChunk) -> str:
    """Format chunk as Server-Sent Events."""
    data: Dict[str, Any] = {
        "text": chunk.text,
        "token_id": chunk.token_id,
    }

    if chunk.is_final:
        data["finish_reason"] = chunk.finish_reason
        if chunk.usage:
            data["usage"] = chunk.usage

    return f"data: {json.dumps(data)}\n\n"


def format_sse_done(generation_id: str, finish_reason: str = "stop") -> str:
    """Format completion event."""
    data = {
        "generation_id": generation_id,
        "finish_reason": finish_reason,
    }
    return f"event: done\ndata: {json.dumps(data)}\n\n"


def format_sse_error(error: str, generation_id: str) -> str:
    """Format error event."""
    data = {
        "generation_id": generation_id,
        "error": error,
    }
    return f"event: error\ndata: {json.dumps(data)}\n\n"


class StreamManager:
    """Manages multiple concurrent streams."""

    def __init__(self, max_concurrent: int = 4):
        self.max_concurrent = max_concurrent
        self.active_streams: Dict[str, StreamingResponse] = {}
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def create_stream(
        self,
        generation_id: str,
        engine,
        prompt: str,
        config,
    ) -> StreamingResponse:
        """Create a new stream."""
        await self._semaphore.acquire()

        stream = StreamingResponse(engine, prompt, config)
        self.active_streams[generation_id] = stream

        return stream

    def cancel_stream(self, generation_id: str) -> bool:
        """Cancel a stream."""
        if generation_id in self.active_streams:
            self.active_streams[generation_id].cancel()
            return True
        return False

    def get_stream(self, generation_id: str) -> Optional[StreamingResponse]:
        """Get stream by ID."""
        return self.active_streams.get(generation_id)

    def remove_stream(self, generation_id: str):
        """Remove completed stream."""
        if generation_id in self.active_streams:
            del self.active_streams[generation_id]
            self._semaphore.release()


# Global stream manager instance
_stream_manager: Optional[StreamManager] = None


def get_stream_manager(max_concurrent: int = 4) -> StreamManager:
    """Get or create global stream manager."""
    global _stream_manager
    if _stream_manager is None:
        _stream_manager = StreamManager(max_concurrent)
    return _stream_manager
