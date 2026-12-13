"""Database repositories for data access."""

from datetime import datetime
from typing import Dict, List, Optional, Sequence
from uuid import UUID

from sqlalchemy import delete, desc, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.app.db.models import Conversation, Message, MessageStatus, Model, RateLimitEntry, User


class UserRepository:
    """Repository for user operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, user: User) -> User:
        self.session.add(user)
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def get_by_id(self, user_id: UUID) -> Optional[User]:
        result = await self.session.execute(select(User).where(User.id == user_id))
        return result.scalar_one_or_none()

    async def get_by_google_sub(self, google_sub: str) -> Optional[User]:
        result = await self.session.execute(select(User).where(User.google_sub == google_sub))
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Optional[User]:
        result = await self.session.execute(select(User).where(User.email == email))
        return result.scalar_one_or_none()

    async def update(self, user_id: UUID, **kwargs) -> Optional[User]:
        user = await self.get_by_id(user_id)
        if user:
            for key, value in kwargs.items():
                if hasattr(user, key):
                    setattr(user, key, value)
            user.updated_at = datetime.utcnow()
            await self.session.flush()
            await self.session.refresh(user)
        return user


class ModelRepository:
    """Repository for model operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, model: Model) -> Model:
        self.session.add(model)
        await self.session.flush()
        await self.session.refresh(model)
        return model

    async def get_by_id(self, model_id: UUID) -> Optional[Model]:
        result = await self.session.execute(select(Model).where(Model.id == model_id))
        return result.scalar_one_or_none()

    async def get_by_key(self, model_key: str) -> Optional[Model]:
        result = await self.session.execute(select(Model).where(Model.model_key == model_key))
        return result.scalar_one_or_none()

    async def list_active(self) -> Sequence[Model]:
        result = await self.session.execute(
            select(Model).where(Model.is_active.is_(True)).order_by(Model.created_at)
        )
        return result.scalars().all()

    async def list_all(self) -> Sequence[Model]:
        result = await self.session.execute(select(Model).order_by(Model.created_at))
        return result.scalars().all()

    async def update(self, model_id: UUID, **kwargs) -> Optional[Model]:
        model = await self.get_by_id(model_id)
        if model:
            for key, value in kwargs.items():
                if hasattr(model, key):
                    setattr(model, key, value)
            await self.session.flush()
            await self.session.refresh(model)
        return model

    async def delete(self, model_id: UUID) -> bool:
        model = await self.get_by_id(model_id)
        if model:
            await self.session.delete(model)
            return True
        return False


class ConversationRepository:
    """Repository for conversation operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, conversation: Conversation) -> Conversation:
        self.session.add(conversation)
        await self.session.flush()
        await self.session.refresh(conversation)
        return conversation

    async def get_by_id(
        self,
        conversation_id: UUID,
        user_id: Optional[UUID] = None,
    ) -> Optional[Conversation]:
        query = (
            select(Conversation)
            .options(selectinload(Conversation.messages))
            .where(Conversation.id == conversation_id)
        )
        if user_id is not None:
            query = query.where(Conversation.user_id == user_id)
        result = await self.session.execute(query)
        return result.scalar_one_or_none()

    async def get_with_messages(
        self,
        conversation_id: UUID,
        user_id: Optional[UUID] = None,
    ) -> Optional[Conversation]:
        return await self.get_by_id(conversation_id, user_id=user_id)

    async def list(
        self,
        limit: int = 50,
        offset: int = 0,
        model_key: Optional[str] = None,
        user_id: Optional[UUID] = None,
    ) -> Sequence[Conversation]:
        query = select(Conversation).order_by(desc(Conversation.updated_at))
        if user_id is not None:
            query = query.where(Conversation.user_id == user_id)
        if model_key:
            query = query.where(Conversation.model_key == model_key)
        query = query.limit(limit).offset(offset)
        result = await self.session.execute(query)
        return result.scalars().all()

    async def get_message_counts(self, conversation_ids: List[UUID]) -> Dict[UUID, int]:
        if not conversation_ids:
            return {}
        result = await self.session.execute(
            select(Message.conversation_id, func.count(Message.id))
            .where(Message.conversation_id.in_(conversation_ids))
            .group_by(Message.conversation_id)
        )
        return {row[0]: int(row[1]) for row in result.all()}

    async def count(
        self,
        model_key: Optional[str] = None,
        user_id: Optional[UUID] = None,
    ) -> int:
        query = select(func.count(Conversation.id))
        if user_id is not None:
            query = query.where(Conversation.user_id == user_id)
        if model_key:
            query = query.where(Conversation.model_key == model_key)
        result = await self.session.execute(query)
        return int(result.scalar_one())

    async def update(
        self,
        conversation_id: UUID,
        user_id: Optional[UUID] = None,
        **kwargs,
    ) -> Optional[Conversation]:
        conversation = await self.get_by_id(conversation_id, user_id=user_id)
        if conversation:
            for key, value in kwargs.items():
                if hasattr(conversation, key):
                    setattr(conversation, key, value)
            conversation.updated_at = datetime.utcnow()
            await self.session.flush()
            await self.session.refresh(conversation)
        return conversation

    async def delete(
        self,
        conversation_id: UUID,
        user_id: Optional[UUID] = None,
    ) -> bool:
        conversation = await self.get_by_id(conversation_id, user_id=user_id)
        if conversation:
            await self.session.delete(conversation)
            await self.session.flush()
            return True
        return False

    async def update_timestamp(self, conversation_id: UUID):
        """Update conversation's updated_at timestamp."""
        await self.session.execute(
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=datetime.utcnow())
        )


class MessageRepository:
    """Repository for message operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, message: Message) -> Message:
        self.session.add(message)
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def get_by_id(self, message_id: UUID) -> Optional[Message]:
        result = await self.session.execute(select(Message).where(Message.id == message_id))
        return result.scalar_one_or_none()

    async def list_by_conversation(
        self,
        conversation_id: UUID,
        limit: Optional[int] = None,
        offset: int = 0,
    ) -> Sequence[Message]:
        query = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at)
        )
        if limit:
            query = query.limit(limit).offset(offset)
        result = await self.session.execute(query)
        return result.scalars().all()

    async def get_last_messages(
        self,
        conversation_id: UUID,
        count: int,
    ) -> Sequence[Message]:
        """Get last N messages for context building."""
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(desc(Message.created_at))
            .limit(count)
        )
        messages = result.scalars().all()
        return list(reversed(messages))

    async def count_by_conversation(self, conversation_id: UUID) -> int:
        result = await self.session.execute(
            select(func.count(Message.id)).where(Message.conversation_id == conversation_id)
        )
        return int(result.scalar_one())

    async def update(self, message_id: UUID, **kwargs) -> Optional[Message]:
        message = await self.get_by_id(message_id)
        if message:
            for key, value in kwargs.items():
                if key == "metadata":
                    message.extra_metadata = value
                elif hasattr(message, key):
                    setattr(message, key, value)
            await self.session.flush()
            await self.session.refresh(message)
        return message

    async def update_status(self, message_id: UUID, status: MessageStatus) -> Optional[Message]:
        val = status.value if isinstance(status, MessageStatus) else status
        return await self.update(message_id, status=val)

    async def append_content(self, message_id: UUID, content: str) -> Optional[Message]:
        """Append content to a streaming message."""
        message = await self.get_by_id(message_id)
        if message:
            message.content += content
            await self.session.flush()
            await self.session.refresh(message)
        return message

    async def delete(self, message_id: UUID) -> bool:
        message = await self.get_by_id(message_id)
        if message:
            await self.session.delete(message)
            return True
        return False

    async def delete_by_conversation(self, conversation_id: UUID) -> int:
        result = await self.session.execute(
            delete(Message).where(Message.conversation_id == conversation_id)
        )
        return int(getattr(result, "rowcount", 0) or 0)


class RateLimitRepository:
    """Persistent sliding-window rate limit storage."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def check_and_record(
        self,
        client_key: str,
        now: float,
        window_start: float,
        limit: int,
    ) -> tuple[bool, int]:
        """Prune expired entries, check count, and record request if allowed."""
        await self.session.execute(
            delete(RateLimitEntry).where(
                RateLimitEntry.client_key == client_key,
                RateLimitEntry.timestamp <= window_start,
            )
        )
        res = await self.session.execute(
            select(func.count(RateLimitEntry.id)).where(
                RateLimitEntry.client_key == client_key,
                RateLimitEntry.timestamp > window_start,
            )
        )
        current_count = int(res.scalar_one())
        if current_count >= limit:
            return False, 0

        self.session.add(RateLimitEntry(client_key=client_key, timestamp=now))
        await self.session.flush()
        remaining = max(0, limit - (current_count + 1))
        return True, remaining
