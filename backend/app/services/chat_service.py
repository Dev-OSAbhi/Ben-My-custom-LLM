"""Chat service for handling generation, streaming, context construction, and cancellation."""

import asyncio
import json
import logging
import time
import uuid
from typing import AsyncGenerator, Dict, List, Optional

from sse_starlette.sse import EventSourceResponse

from backend.app.config import settings
from backend.app.db import ConversationRepository, MessageRepository
from backend.app.db.connection import get_db_manager
from backend.app.db.models import Conversation, Message, MessageRole, MessageStatus
from backend.app.model_manager import get_model_manager
from backend.app.model_manager.registry import get_registry
from backend.app.schemas.chat import ChatRequest, ChatResponse
from models.inference import GenerationCancelledError, GenerationConfig
from models.tokenizer import ChatTemplate, apply_chat_template

logger = logging.getLogger(__name__)


class ChatServiceError(Exception):
    """Base error for chat service."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ModelNotFoundError(ChatServiceError):
    def __init__(self, model_id: str):
        super().__init__(f"Model not found: {model_id}", status_code=404)


class ModelInactiveError(ChatServiceError):
    def __init__(self, model_id: str):
        super().__init__(f"Model is inactive: {model_id}", status_code=400)


class ModelArtifactMissingError(ChatServiceError):
    def __init__(self, model_id: str):
        super().__init__(f"Model artifacts unavailable for: {model_id}", status_code=503)


class ConversationNotFoundError(ChatServiceError):
    def __init__(self):
        super().__init__("Conversation not found", status_code=404)


class QueueFullError(ChatServiceError):
    def __init__(self):
        super().__init__("Inference queue is full; please try again shortly", status_code=429)


class ContextLengthExceededError(ChatServiceError):
    def __init__(self, prompt_tokens: int, max_prompt_tokens: int):
        super().__init__(
            f"Prompt ({prompt_tokens} tokens) exceeds available context budget ({max_prompt_tokens} tokens)",
            status_code=400,
        )


# Process-wide generation cancellation & concurrency coordination
_active_generations: Dict[str, asyncio.Event] = {}
_generation_owners: Dict[str, Optional[uuid.UUID]] = {}
_job_semaphore: Optional[asyncio.Semaphore] = None
_queued_jobs: int = 0


def _get_job_semaphore() -> asyncio.Semaphore:
    global _job_semaphore
    if _job_semaphore is None:
        _job_semaphore = asyncio.Semaphore(max(1, settings.max_active_jobs))
    return _job_semaphore


def reset_generation_state():
    """Reset active generation tracking (for tests)."""
    global _job_semaphore, _queued_jobs
    _active_generations.clear()
    _generation_owners.clear()
    _job_semaphore = None
    _queued_jobs = 0


def register_generation(
    generation_id: str, user_id: Optional[uuid.UUID] = None
) -> asyncio.Event:
    event = asyncio.Event()
    _active_generations[generation_id] = event
    _generation_owners[generation_id] = user_id
    return event


def unregister_generation(generation_id: str):
    _active_generations.pop(generation_id, None)
    _generation_owners.pop(generation_id, None)


def request_generation_cancellation(
    generation_id: str, user_id: Optional[uuid.UUID] = None
) -> bool:
    event = _active_generations.get(generation_id)
    if event is None:
        return False
    if user_id is not None and _generation_owners.get(generation_id) != user_id:
        return False
    event.set()
    return True


def is_generation_active(generation_id: str) -> bool:
    return generation_id in _active_generations


class ChatService:
    """Service for handling chat operations, SSE streaming, and cancellation."""

    def __init__(self, session):
        self.session = session
        self.conv_repo = ConversationRepository(session)
        self.msg_repo = MessageRepository(session)
        self.manager = get_model_manager()
        self.registry = get_registry()

    async def chat(
        self, request: ChatRequest, user_id: Optional[uuid.UUID] = None
    ) -> ChatResponse:
        """Generate a chat response (non-streaming)."""
        request.stream = False
        return await self._chat_internal(request, user_id=user_id)

    async def chat_stream(
        self, request: ChatRequest, user_id: Optional[uuid.UUID] = None
    ) -> EventSourceResponse:
        """Generate a chat response with streaming (SSE)."""
        request.stream = True
        return await self._chat_internal(request, user_id=user_id)

    async def _chat_internal(
        self, request: ChatRequest, user_id: Optional[uuid.UUID] = None
    ):
        global _queued_jobs

        metadata = self.registry.get(request.model)
        if not metadata:
            raise ModelNotFoundError(request.model)
        if not metadata.is_active:
            raise ModelInactiveError(request.model)

        if _queued_jobs >= settings.queue_length:
            raise QueueFullError()

        conversation_id = request.conversation_id
        if conversation_id:
            try:
                conv_uuid = uuid.UUID(conversation_id)
            except ValueError as exc:
                raise ChatServiceError("Invalid conversation ID", status_code=400) from exc
            conversation = await self.conv_repo.get_by_id(conv_uuid, user_id=user_id)
            if not conversation:
                raise ConversationNotFoundError()
        else:
            title = request.message.strip()[:100] or "New Chat"
            conversation = Conversation(
                user_id=user_id, title=title, model_key=request.model
            )
            conversation = await self.conv_repo.create(conversation)
            conversation_id = str(conversation.id)

        user_message = Message(
            conversation_id=uuid.UUID(conversation_id),
            role=MessageRole.USER.value,
            content=request.message,
            status=MessageStatus.COMPLETE.value,
            model_key=request.model,
        )
        await self.msg_repo.create(user_message)
        await self.session.commit()

        messages = await self._build_context(conversation_id)

        try:
            engine = await self.manager.get_model(request.model)
        except FileNotFoundError as exc:
            logger.error(f"Missing artifact for model {request.model}: {exc}")
            raise ModelArtifactMissingError(request.model) from exc
        except ValueError as exc:
            raise ChatServiceError(str(exc), status_code=400) from exc

        requested_max_new = (
            request.generation.max_new_tokens
            if request.generation
            else min(256, settings.max_new_tokens)
        )
        max_new_tokens = min(
            requested_max_new,
            settings.max_new_tokens,
            max(1, metadata.context_length - 1),
        )

        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=request.generation.temperature if request.generation else settings.default_temperature,
            top_k=request.generation.top_k if request.generation else settings.default_top_k,
            top_p=request.generation.top_p if request.generation else settings.default_top_p,
            repetition_penalty=request.generation.repetition_penalty if request.generation else 1.0,
            eos_token_id=engine.tokenizer.eos_token_id,
            stop_tokens=request.generation.stop_tokens if request.generation else None,
            stop_sequences=request.generation.stop_sequences if request.generation else None,
        )

        prompt, prompt_tokens = self._build_prompt_within_budget(
            messages=messages,
            tokenizer=engine.tokenizer,
            context_length=engine.model.config.context_length,
            max_new_tokens=gen_config.max_new_tokens,
            training_stage=metadata.training_stage,
        )

        generation_id = str(uuid.uuid4())
        start_time = time.time()

        if request.stream:
            return EventSourceResponse(
                self._stream_generation(
                    prompt=prompt,
                    prompt_tokens=prompt_tokens,
                    gen_config=gen_config,
                    generation_id=generation_id,
                    conversation_id=conversation_id,
                    model_key=request.model,
                    start_time=start_time,
                    user_id=user_id,
                ),
                media_type="text/event-stream",
            )

        semaphore = _get_job_semaphore()
        _queued_jobs += 1
        cancel_event = register_generation(generation_id, user_id=user_id)
        try:
            async with semaphore:
                async with self.manager.use_model(request.model) as active_engine:
                    chunks: List[str] = []

                    async def _collect():
                        async for chunk in active_engine.astream_generate(
                            prompt,
                            gen_config,
                            cancel_event=cancel_event,
                        ):
                            chunks.append(chunk)

                    await asyncio.wait_for(_collect(), timeout=settings.request_timeout)
                    full_response = "".join(chunks)
                    completion_tokens = len(
                        active_engine.tokenizer.encode(full_response, add_special_tokens=False)
                    )
        except GenerationCancelledError as exc:
            raise ChatServiceError("Generation cancelled", status_code=499) from exc
        except asyncio.TimeoutError as exc:
            raise ChatServiceError("Generation timed out", status_code=504) from exc
        finally:
            _queued_jobs = max(0, _queued_jobs - 1)
            unregister_generation(generation_id)

        generation_time_ms = int((time.time() - start_time) * 1000)

        assistant_message = Message(
            conversation_id=uuid.UUID(conversation_id),
            role=MessageRole.ASSISTANT.value,
            content=full_response,
            status=MessageStatus.COMPLETE.value,
            model_key=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            generation_time_ms=generation_time_ms,
        )
        await self.msg_repo.create(assistant_message)
        await self.conv_repo.update_timestamp(uuid.UUID(conversation_id))
        await self.session.commit()

        return ChatResponse(
            generation_id=generation_id,
            conversation_id=conversation_id,
            message=full_response,
            model=request.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            generation_time_ms=generation_time_ms,
        )

    async def _stream_generation(
        self,
        prompt: str,
        prompt_tokens: int,
        gen_config: GenerationConfig,
        generation_id: str,
        conversation_id: str,
        model_key: str,
        start_time: float,
        user_id: Optional[uuid.UUID] = None,
    ) -> AsyncGenerator[dict, None]:
        """Stream SSE events (token / done / error) using an independent DB session."""
        global _queued_jobs

        db = get_db_manager()
        cancel_event = register_generation(generation_id, user_id=user_id)
        semaphore = _get_job_semaphore()
        _queued_jobs += 1

        async with db.session() as stream_session:
            msg_repo = MessageRepository(stream_session)
            conv_repo = ConversationRepository(stream_session)

            assistant_message = Message(
                conversation_id=uuid.UUID(conversation_id),
                role=MessageRole.ASSISTANT.value,
                content="",
                status=MessageStatus.STREAMING.value,
                model_key=model_key,
                prompt_tokens=prompt_tokens,
            )
            assistant_message = await msg_repo.create(assistant_message)
            await stream_session.commit()

            full_response = ""
            chunk_count = 0

            try:
                async with semaphore:
                    async with self.manager.use_model(model_key) as active_engine:
                        async for chunk in active_engine.astream_generate(
                            prompt,
                            gen_config,
                            cancel_event=cancel_event,
                        ):
                            if (time.time() - start_time) > settings.request_timeout:
                                raise asyncio.TimeoutError("Generation timed out")

                            full_response += chunk
                            chunk_count += 1

                            if chunk_count % 10 == 0:
                                await msg_repo.update(assistant_message.id, content=full_response)
                                await stream_session.commit()

                            yield {
                                "event": "token",
                                "data": json.dumps({
                                    "text": chunk,
                                    "generation_id": generation_id,
                                    "conversation_id": conversation_id,
                                }),
                            }

                        completion_tokens = len(
                            active_engine.tokenizer.encode(full_response, add_special_tokens=False)
                        )

                await msg_repo.update(
                    assistant_message.id,
                    content=full_response,
                    status=MessageStatus.COMPLETE.value,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=prompt_tokens + completion_tokens,
                    generation_time_ms=int((time.time() - start_time) * 1000),
                )
                await conv_repo.update_timestamp(uuid.UUID(conversation_id))
                await stream_session.commit()

                finish_reason = "length" if chunk_count >= gen_config.max_new_tokens else "stop"
                yield {
                    "event": "done",
                    "data": json.dumps({
                        "generation_id": generation_id,
                        "conversation_id": conversation_id,
                        "finish_reason": finish_reason,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "is_final": True,
                    }),
                }

            except (GenerationCancelledError, asyncio.CancelledError):
                await msg_repo.update(
                    assistant_message.id,
                    content=full_response,
                    status=MessageStatus.CANCELLED.value,
                    generation_time_ms=int((time.time() - start_time) * 1000),
                )
                await stream_session.commit()
                yield {
                    "event": "done",
                    "data": json.dumps({
                        "generation_id": generation_id,
                        "conversation_id": conversation_id,
                        "finish_reason": "cancelled",
                        "is_final": True,
                    }),
                }
            except asyncio.TimeoutError:
                await msg_repo.update(
                    assistant_message.id,
                    content=full_response,
                    status=MessageStatus.FAILED.value,
                    error_message="Generation timed out",
                )
                await stream_session.commit()
                yield {
                    "event": "error",
                    "data": json.dumps({
                        "error": "Generation timed out",
                        "generation_id": generation_id,
                        "conversation_id": conversation_id,
                        "is_final": True,
                    }),
                }
            except Exception as exc:
                logger.exception(f"Streaming generation {generation_id} failed: {exc}")
                await msg_repo.update(
                    assistant_message.id,
                    content=full_response,
                    status=MessageStatus.FAILED.value,
                    error_message="Generation failed",
                )
                await stream_session.commit()
                yield {
                    "event": "error",
                    "data": json.dumps({
                        "error": "Generation failed due to an internal error",
                        "generation_id": generation_id,
                        "conversation_id": conversation_id,
                        "is_final": True,
                    }),
                }
            finally:
                _queued_jobs = max(0, _queued_jobs - 1)
                unregister_generation(generation_id)

    async def _build_context(self, conversation_id: str) -> List[dict]:
        """Fetch recent completed/user messages for context construction."""
        messages = await self.msg_repo.get_last_messages(uuid.UUID(conversation_id), count=40)
        return [
            {"role": msg.role, "content": msg.content}
            for msg in messages
            if msg.status != MessageStatus.FAILED.value
        ]

    def _format_messages(self, messages: List[dict], training_stage: str) -> str:
        """Format conversation history according to the model's training stage."""
        if training_stage == "pretrained":
            return "\n\n".join(msg["content"] for msg in messages if msg.get("content"))
        return apply_chat_template(
            messages,
            template=ChatTemplate.CHATML,
            add_generation_prompt=True,
        )

    def _build_prompt_within_budget(
        self,
        messages: List[dict],
        tokenizer,
        context_length: int,
        max_new_tokens: int,
        training_stage: str = "instruction_tuned",
    ) -> tuple[str, int]:
        """Keep the most recent messages while preserving valid message boundaries."""
        max_prompt_tokens = max(1, context_length - max_new_tokens)

        # Try including progressively fewer older messages while always keeping the latest user message
        for start_idx in range(len(messages)):
            candidate = messages[start_idx:]
            prompt = self._format_messages(candidate, training_stage)
            n_tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            if n_tokens <= max_prompt_tokens:
                return prompt, n_tokens

        # Even the single latest message alone exceeded budget
        latest_prompt = self._format_messages(messages[-1:], training_stage)
        n_tokens = len(tokenizer.encode(latest_prompt, add_special_tokens=False))
        raise ContextLengthExceededError(n_tokens, max_prompt_tokens)

    async def cancel_generation(
        self, generation_id: str, user_id: Optional[uuid.UUID] = None
    ) -> dict:
        """Request cancellation of an active generation."""
        cancelled = request_generation_cancellation(generation_id, user_id=user_id)
        return {
            "status": "cancelled" if cancelled else "not_found",
            "generation_id": generation_id,
            "active": cancelled,
        }
