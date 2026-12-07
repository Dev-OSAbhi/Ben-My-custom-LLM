#!/usr/bin/env python
"""Convert a full training checkpoint into a lightweight inference model artifact."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.architecture import GPT, ModelConfig


def convert_checkpoint(
    input_path: Path,
    output_path: Path,
    dtype: str = "bfloat16",
    model_id: str | None = None,
    display_name: str | None = None,
    description: str | None = None,
    tokenizer_path: str = "artifacts/tokenizer",
    training_stage: str = "pretrained",
    base_model_id: str | None = None,
    registry_path: Path | None = None,
) -> dict:
    """Strip optimizer/scheduler/RNG states and optionally update model_registry.json."""
    checkpoint = torch.load(str(input_path), map_location="cpu", weights_only=False)

    if "config" not in checkpoint:
        raise ValueError(f"Checkpoint {input_path} does not contain 'config'")

    cfg_dict = dict(checkpoint["config"])
    cfg_dict.pop("training", None)
    model_config = ModelConfig.from_dict(cfg_dict)

    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint
    model = GPT(model_config)
    model.load_state_dict(state_dict, strict=True)

    target_dtype = getattr(torch, dtype, torch.bfloat16)
    if target_dtype != torch.float32:
        model = model.to(dtype=target_dtype)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_inference_model(str(output_path))

    param_count = model.num_parameters()
    meta = {
        "source_checkpoint": str(input_path),
        "output_checkpoint": str(output_path),
        "step": checkpoint.get("step", 0),
        "parameter_count": param_count,
        "dtype": dtype,
        "context_length": model_config.context_length,
        "architecture": model_config.architecture,
    }

    if registry_path is not None and model_id:
        registry_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {"models": []}
        if registry_path.exists():
            with open(registry_path, "r", encoding="utf-8") as f:
                existing = json.load(f)

        entry = {
            "model_id": model_id,
            "display_name": display_name or model_id,
            "description": description or f"{model_id} checkpoint",
            "architecture": model_config.architecture,
            "parameter_count": param_count,
            "checkpoint_path": str(output_path),
            "tokenizer_path": tokenizer_path,
            "context_length": model_config.context_length,
            "dtype": dtype,
            "training_stage": training_stage,
            "base_model_id": base_model_id,
            "version": "1.0.0",
            "is_active": True,
        }
        models_list = [m for m in existing.get("models", []) if m.get("model_id") != model_id]
        models_list.append(entry)
        with open(registry_path, "w", encoding="utf-8") as f:
            json.dump({"models": models_list}, f, indent=2)

    return meta


def main():
    parser = argparse.ArgumentParser(description="Convert training checkpoint to inference artifact")
    parser.add_argument("--input", required=True, help="Input training checkpoint path (.pt)")
    parser.add_argument("--output", required=True, help="Output inference model path (e.g. artifacts/gpt-base/model.pt)")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"], help="Target weight dtype")
    parser.add_argument("--model-id", default=None, help="Optional model_id to register in model_registry.json")
    parser.add_argument("--display-name", default=None, help="Display name for registry")
    parser.add_argument("--description", default=None, help="Description for registry")
    parser.add_argument("--tokenizer-path", default="artifacts/tokenizer", help="Paired tokenizer directory")
    parser.add_argument("--training-stage", default="pretrained", choices=["pretrained", "instruction_tuned"])
    parser.add_argument("--base-model-id", default=None, help="Base model ID if instruction-tuned")
    parser.add_argument("--registry", default="artifacts/model_registry.json", help="Path to model_registry.json")
    args = parser.parse_args()

    meta = convert_checkpoint(
        input_path=Path(args.input),
        output_path=Path(args.output),
        dtype=args.dtype,
        model_id=args.model_id,
        display_name=args.display_name,
        description=args.description,
        tokenizer_path=args.tokenizer_path,
        training_stage=args.training_stage,
        base_model_id=args.base_model_id,
        registry_path=Path(args.registry) if args.model_id else None,
    )
    print("Converted checkpoint:", json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
