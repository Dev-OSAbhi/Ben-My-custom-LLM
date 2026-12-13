"""Conversation service for handling conversation CRUD operations."""

import uuid
from typing import List, Optional

from backend.app.db import ConversationRepository, MessageRepository
from backend.app.db.models import Conversation
from backend.app.schemas.conversation import (
    ConversationCreate,
    ConversationListResponse,
    ConversationResponse,
    ConversationUpdate,
    MessageResponse,
)


class ConversationServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ConversationService:
    """Service for handling conversation operations."""

    def __init__(self, session):
        self.session = session
        self.conv_repo = ConversationRepository(session)
        self.msg_repo = MessageRepository(session)

    def _to_message_response(self, m) -> MessageResponse:
        return MessageResponse(
            id=str(m.id),
            conversation_id=str(m.conversation_id),
            role=m.role,
            content=m.content,
            status=m.status,
            model_key=m.model_key,
            prompt_tokens=m.prompt_tokens,
            completion_tokens=m.completion_tokens,
            total_tokens=m.total_tokens,
            generation_time_ms=m.generation_time_ms,
            error_message=m.error_message,
            metadata=m.extra_metadata,
            created_at=m.created_at,
        )

    def _parse_uuid(self, conversation_id: str) -> uuid.UUID:
        try:
            return uuid.UUID(conversation_id)
        except ValueError as exc:
            raise ConversationServiceError("Invalid conversation ID", status_code=400) from exc

    async def create_conversation(
        self,
        request: ConversationCreate,
        user_id: Optional[uuid.UUID] = None,
    ) -> ConversationResponse:
        conversation = Conversation(
            user_id=user_id,
            title=request.title or "New Chat",
            model_key=request.model_key,
        )
        conversation = await self.conv_repo.create(conversation)
        await self.session.commit()

        return ConversationResponse(
            id=str(conversation.id),
            user_id=str(conversation.user_id) if conversation.user_id else None,
            title=conversation.title,
            model_key=conversation.model_key,
            model_id=str(conversation.model_id) if conversation.model_id else None,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            message_count=0,
        )

    async def list_conversations(
        self,
        limit: int = 50,
        offset: int = 0,
        model_key: Optional[str] = None,
        user_id: Optional[uuid.UUID] = None,
    ) -> ConversationListResponse:
        conversations = list(
            await self.conv_repo.list(
                limit=limit, offset=offset, model_key=model_key, user_id=user_id
            )
        )
        total = await self.conv_repo.count(model_key=model_key, user_id=user_id)
        counts = await self.conv_repo.get_message_counts([c.id for c in conversations])

        return ConversationListResponse(
            conversations=[
                ConversationResponse(
                    id=str(c.id),
                    user_id=str(c.user_id) if c.user_id else None,
                    title=c.title,
                    model_key=c.model_key,
                    model_id=str(c.model_id) if c.model_id else None,
                    created_at=c.created_at,
                    updated_at=c.updated_at,
                    message_count=counts.get(c.id, 0),
                )
                for c in conversations
            ],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get_conversation(
        self,
        conversation_id: str,
        include_messages: bool = False,
        user_id: Optional[uuid.UUID] = None,
    ) -> ConversationResponse:
        conv_uuid = self._parse_uuid(conversation_id)
        conversation = await self.conv_repo.get_by_id(conv_uuid, user_id=user_id)
        if not conversation:
            raise ConversationServiceError("Conversation not found", status_code=404)

        message_count = await self.msg_repo.count_by_conversation(conv_uuid)
        messages = None
        if include_messages:
            rows = await self.msg_repo.list_by_conversation(conv_uuid)
            messages = [self._to_message_response(m) for m in rows]

        return ConversationResponse(
            id=str(conversation.id),
            user_id=str(conversation.user_id) if conversation.user_id else None,
            title=conversation.title,
            model_key=conversation.model_key,
            model_id=str(conversation.model_id) if conversation.model_id else None,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            message_count=message_count,
            messages=messages,
        )

    async def update_conversation(
        self,
        conversation_id: str,
        request: ConversationUpdate,
        user_id: Optional[uuid.UUID] = None,
    ) -> ConversationResponse:
        conv_uuid = self._parse_uuid(conversation_id)
        conversation = await self.conv_repo.update(
            conv_uuid, user_id=user_id, title=request.title
        )
        if not conversation:
            raise ConversationServiceError("Conversation not found", status_code=404)
        await self.session.commit()

        message_count = await self.msg_repo.count_by_conversation(conv_uuid)
        return ConversationResponse(
            id=str(conversation.id),
            user_id=str(conversation.user_id) if conversation.user_id else None,
            title=conversation.title,
            model_key=conversation.model_key,
            model_id=str(conversation.model_id) if conversation.model_id else None,
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
            message_count=message_count,
        )

    async def delete_conversation(
        self,
        conversation_id: str,
        user_id: Optional[uuid.UUID] = None,
    ) -> dict:
        conv_uuid = self._parse_uuid(conversation_id)
        success = await self.conv_repo.delete(conv_uuid, user_id=user_id)
        if not success:
            raise ConversationServiceError("Conversation not found", status_code=404)
        await self.session.commit()
        return {"status": "deleted", "conversation_id": conversation_id}

    async def get_conversation_messages(
        self,
        conversation_id: str,
        limit: int = 100,
        offset: int = 0,
        user_id: Optional[uuid.UUID] = None,
    ) -> List[MessageResponse]:
        conv_uuid = self._parse_uuid(conversation_id)
        conversation = await self.conv_repo.get_by_id(conv_uuid, user_id=user_id)
        if not conversation:
            raise ConversationServiceError("Conversation not found", status_code=404)
        rows = await self.msg_repo.list_by_conversation(conv_uuid, limit=limit, offset=offset)
        return [self._to_message_response(m) for m in rows]
