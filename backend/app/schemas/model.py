"""Model schemas."""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class ModelMetadata(BaseModel):
    """Model metadata from registry."""

    model_config = ConfigDict(from_attributes=True)

    model_id: str
    display_name: str
    description: str
    architecture: str
    parameter_count: int
    checkpoint_path: str
    tokenizer_path: str
    context_length: int
    dtype: str
    training_stage: str
    base_model_id: Optional[str] = None
    version: str = "1.0.0"
    is_active: bool = True


class ModelListResponse(BaseModel):
    """Response for listing models."""
    models: List[ModelMetadata]
    total: int


class ModelDetailResponse(BaseModel):
    """Detailed model information including runtime status."""
    model_id: str
    display_name: str
    description: str
    architecture: str
    parameter_count: int
    checkpoint_path: str
    tokenizer_path: str
    context_length: int
    dtype: str
    training_stage: str
    base_model_id: Optional[str] = None
    version: str = "1.0.0"
    is_active: bool = True
    loaded: bool = False
    device: str = "cpu"
    dtype_runtime: str = "float32"


class ModelLoadRequest(BaseModel):
    """Request to load a model."""
    pass


class ModelLoadResponse(BaseModel):
    """Response after loading or unloading a model."""
    status: str
    model_id: str


class ModelStatusResponse(BaseModel):
    """Model loading status."""
    model_id: str
    loaded: bool
    device: str
    dtype: str
