"""Evaluation utilities for language models."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

if TYPE_CHECKING:
    from models.architecture import GPT


@dataclass
class EvaluationResult:
    """Result of model evaluation."""
    perplexity: float
    loss: float
    num_tokens: int
    num_samples: int
    metrics: Dict[str, float]


def compute_perplexity(
    model: "GPT",
    dataloader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> EvaluationResult:
    """
    Compute perplexity on a dataset.

    Args:
        model: Language model
        dataloader: DataLoader with input_ids and labels
        device: Device to run on
        max_batches: Maximum number of batches to evaluate
        dtype: Computation dtype

    Returns:
        EvaluationResult with perplexity and loss
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    num_samples = 0

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if max_batches and i >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
                with torch.amp.autocast(device_type="cuda", dtype=dtype):
                    loss, _ = model.compute_loss(input_ids, labels=labels)
            else:
                loss, _ = model.compute_loss(input_ids, labels=labels)

            # Weight by number of valid tokens
            num_valid = (labels != -100).sum().item()
            total_loss += loss.item() * num_valid
            total_tokens += num_valid
            num_samples += input_ids.size(0)

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = torch.exp(torch.tensor(avg_loss)).item() if avg_loss < 20 else float("inf")

    return EvaluationResult(
        perplexity=perplexity,
        loss=avg_loss,
        num_tokens=total_tokens,
        num_samples=num_samples,
        metrics={"loss": avg_loss, "perplexity": perplexity},
    )


def evaluate_generation(
    model: "GPT",
    tokenizer,
    prompts: List[str],
    generation_config,
    device: torch.device,
    max_new_tokens: int = 256,
) -> List[Dict[str, Any]]:
    """
    Evaluate model on generation tasks.

    Args:
        model: Language model
        tokenizer: Tokenizer
        prompts: List of prompts
        generation_config: Generation configuration
        device: Device
        max_new_tokens: Max tokens to generate

    Returns:
        List of generation results
    """
    model.eval()
    results = []

    for prompt in prompts:
        input_ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=generation_config.temperature,
                top_k=generation_config.top_k,
                top_p=generation_config.top_p,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode only new tokens
        new_tokens = output_ids[0, input_ids.size(1):]
        generated_text = tokenizer.decode(new_tokens.tolist())

        results.append({
            "prompt": prompt,
            "generated": generated_text,
            "full_text": tokenizer.decode(output_ids[0].tolist()),
        })

    return results


def run_evaluation_suite(
    model: "GPT",
    tokenizer,
    eval_dataloader: DataLoader,
    generation_prompts: List[str],
    generation_config,
    device: torch.device,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run full evaluation suite.

    Args:
        model: Language model
        tokenizer: Tokenizer
        eval_dataloader: Evaluation dataloader
        generation_prompts: Prompts for generation evaluation
        generation_config: Generation config
        device: Device
        output_dir: Optional directory to save results

    Returns:
        Dictionary with all evaluation results
    """
    # Perplexity evaluation
    print("Computing perplexity...")
    ppl_result = compute_perplexity(model, eval_dataloader, device)

    # Generation evaluation
    print("Evaluating generation...")
    gen_results = evaluate_generation(
        model, tokenizer, generation_prompts, generation_config, device
    )

    # Compile results
    results = {
        "perplexity": ppl_result.perplexity,
        "loss": ppl_result.loss,
        "num_eval_tokens": ppl_result.num_tokens,
        "generations": gen_results,
    }

    # Save if output dir provided
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        with open(output_path / "eval_results.json", "w") as f:
            json.dump(results, f, indent=2)

        # Save generations separately for readability
        with open(output_path / "generations.jsonl", "w") as f:
            for gen in gen_results:
                f.write(json.dumps(gen) + "\n")

    return results


def compare_models(
    model_a: "GPT",
    model_b: "GPT",
    tokenizer,
    prompts: List[str],
    generation_config,
    device: torch.device,
) -> Dict[str, Any]:
    """
    Compare two models on the same prompts.

    Args:
        model_a: First model
        model_b: Second model
        tokenizer: Tokenizer
        prompts: Evaluation prompts
        generation_config: Generation config
        device: Device

    Returns:
        Comparison results
    """
    results_a = evaluate_generation(model_a, tokenizer, prompts, generation_config, device)
    results_b = evaluate_generation(model_b, tokenizer, prompts, generation_config, device)

    comparison = []
    for prompt, gen_a, gen_b in zip(prompts, results_a, results_b):
        comparison.append({
            "prompt": prompt,
            "model_a": gen_a["generated"],
            "model_b": gen_b["generated"],
        })

    return {
        "comparison": comparison,
        "model_a_generations": results_a,
        "model_b_generations": results_b,
    }


def main():
    import argparse

    from models.architecture import GPT, ModelConfig
    from models.data import PretrainingDataset, create_dataloader

    parser = argparse.ArgumentParser(description="Evaluate model perplexity")
    parser.add_argument("--model-path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer-path", type=str, default="artifacts/tokenizer", help="Tokenizer dir")
    parser.add_argument("--config", type=str, default="models/configs/gpt_base_150m.yaml", help="Model config YAML")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory containing val.bin")
    parser.add_argument("--val-file", type=str, default=None, help="Explicit .bin file path")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size")
    parser.add_argument("--max-samples", type=int, default=100, help="Max batches to evaluate")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=False)
    if "config" in checkpoint:
        cfg_dict = dict(checkpoint["config"])
        cfg_dict.pop("training", None)
        model_cfg = ModelConfig.from_dict(cfg_dict)
    else:
        model_cfg = ModelConfig.from_yaml(args.config)

    model = GPT(model_cfg)
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    model.load_state_dict(state)
    model = model.to(device=device, dtype=dtype)

    val_path = args.val_file or str(Path(args.data_dir) / "val.bin")
    ds = PretrainingDataset(val_path, block_size=model_cfg.context_length, split="val")
    loader = create_dataloader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False, drop_last=False)

    res = compute_perplexity(model, loader, device=device, max_batches=args.max_samples, dtype=dtype)
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    payload = {
        "perplexity": res.perplexity,
        "loss": res.loss,
        "num_tokens": res.num_tokens,
        "num_samples": res.num_samples,
        "model_path": args.model_path,
        "val_path": val_path,
    }
    with open(output_path / "perplexity_results.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Perplexity: {res.perplexity:.4f} | Loss: {res.loss:.4f} | Tokens: {res.num_tokens}")


if __name__ == "__main__":
    main()
