#!/usr/bin/env python
"""Compute exact parameter counts from a model YAML config or checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.architecture import GPT, ModelConfig


def count_model_parameters(config_path: str | None = None, checkpoint_path: str | None = None) -> dict:
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        cfg_dict = dict(ckpt["config"])
        cfg_dict.pop("training", None)
        config = ModelConfig.from_dict(cfg_dict)
    elif config_path:
        config = ModelConfig.from_yaml(config_path)
    else:
        raise ValueError("Provide --config or --checkpoint")

    # Instantiate on meta device when possible to count without allocating RAM
    with torch.device("meta"):
        model = GPT(config)

    total = model.num_parameters(only_trainable=False)
    trainable = model.num_parameters(only_trainable=True)
    breakdown = model.parameter_summary()

    return {
        "name": config.name,
        "architecture": config.architecture,
        "total_parameters": total,
        "trainable_parameters": trainable,
        "estimated_formula_parameters": config.n_params,
        "tie_embeddings": config.tie_embeddings,
        "breakdown": breakdown,
    }


def main():
    parser = argparse.ArgumentParser(description="Count exact GPT model parameters")
    parser.add_argument("--config", type=str, default="models/configs/gpt_base_150m.yaml", help="Model YAML config")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint .pt path")
    parser.add_argument("--json", action="store_true", help="Output JSON")
    args = parser.parse_args()

    result = count_model_parameters(
        config_path=None if args.checkpoint else args.config,
        checkpoint_path=args.checkpoint,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"Model: {result['name']} ({result['architecture']})")
        print(f"Exact total parameters:     {result['total_parameters']:,}")
        print(f"Trainable parameters:       {result['trainable_parameters']:,}")
        print(f"Config formula estimate:    {result['estimated_formula_parameters']:,}")
        print(f"Weight tying:               {result['tie_embeddings']}")
        print("Breakdown by module:")
        for mod, cnt in result["breakdown"].items():
            print(f"  - {mod}: {cnt:,}")


if __name__ == "__main__":
    main()
