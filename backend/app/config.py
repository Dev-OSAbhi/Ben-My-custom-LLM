"""Backend configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, List, Optional, Union

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_ROOT_ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


@dataclass
class ModelConfig:
    """Configuration for a single model."""
    model_id: str
    display_name: str
    description: str
    checkpoint_path: str
    tokenizer_path: str
    context_length: int = 2048
    parameter_count: int = 0
    is_active: bool = True


class Settings(BaseSettings):
    """Application settings from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(_ROOT_ENV_FILE),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False
    reload: bool = False

    # Database
    database_url: str = "postgresql+asyncpg://llm_studio:password@localhost:5432/llm_studio"
    database_pool_size: int = 10
    database_max_overflow: int = 20
    fallback_to_sqlite: bool = True
    sqlite_fallback_url: str = "sqlite+aiosqlite:///artifacts/llm_studio.db"

    # Model artifacts & registry
    artifacts_dir: str = "artifacts"
    model_registry_path: str = "artifacts/model_registry.json"

    # Inference & concurrency
    max_concurrent_requests: int = 4
    max_active_jobs: int = 1
    queue_length: int = 10
    max_loaded_models: int = 1
    request_timeout: int = 300
    max_new_tokens: int = 2048
    default_temperature: float = 0.7
    default_top_k: int = 50
    default_top_p: float = 0.9

    # GPU
    device: str = "cuda"
    dtype: str = "bfloat16"
    gpu_memory_fraction: float = 0.9

    # CORS
    cors_origins: Annotated[List[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, v: Union[str, List[str]]) -> List[str]:
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json
                return json.loads(v)
            return [origin.strip() for origin in v.split(",") if origin.strip()]
        return v

    # Logging
    log_level: str = "INFO"
    log_format: str = "json"

    # Authentication & Google OAuth
    enable_auth: bool = True
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expiration_minutes: int = 60
    auth_demo_username: str = "admin"
    auth_demo_password: str = "change-me"
    google_client_id: Optional[str] = None
    google_client_secret: Optional[str] = None
    google_redirect_uri: str = "http://localhost:8000/api/auth/google/callback"
    frontend_url: str = "http://localhost:5173"

    # Rate limiting
    rate_limit_requests: int = 60
    rate_limit_window: int = 60  # seconds
    rate_limit_persistent: bool = True


# Global settings instance
settings = Settings()


# Default model registry (in-memory convenience helpers)
MODEL_REGISTRY: dict[str, ModelConfig] = {}


def get_model_config(model_id: str) -> Optional[ModelConfig]:
    """Get model configuration by ID."""
    return MODEL_REGISTRY.get(model_id)


def register_model(config: ModelConfig):
    """Register a model configuration."""
    MODEL_REGISTRY[config.model_id] = config


def list_models() -> list[ModelConfig]:
    """List all registered models."""
    return [m for m in MODEL_REGISTRY.values() if m.is_active]


def get_default_model() -> Optional[ModelConfig]:
    """Get the default model (first active)."""
    models = list_models()
    return models[0] if models else None
