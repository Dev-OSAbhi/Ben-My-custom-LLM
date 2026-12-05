"""API module."""

from .routes_auth import router as auth_router
from .routes_chat import router as chat_router
from .routes_conversations import router as conversations_router
from .routes_health import router as health_router
from .routes_models import router as models_router

__all__ = [
    "models_router",
    "chat_router",
    "conversations_router",
    "health_router",
    "auth_router",
]
