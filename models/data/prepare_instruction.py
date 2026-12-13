"""Prepare instruction fine-tuning data in ChatML format."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

CURATED_QA_BANK: List[Dict[str, str]] = [
    {
        "category": "definitions",
        "question": "What is a binary search tree?",
        "answer": "A binary search tree is a binary tree in which each node's left subtree contains values smaller than the node's key and its right subtree contains values greater than the node's key.",
    },
    {
        "category": "definitions",
        "question": "Define machine learning.",
        "answer": "Machine learning is a subfield of artificial intelligence that develops algorithms capable of learning patterns from data rather than following explicitly programmed rules.",
    },
    {
        "category": "definitions",
        "question": "Explain gradient descent in simple terms.",
        "answer": "Gradient descent is an iterative optimization algorithm that updates model parameters in the opposite direction of the loss function's gradient to minimize error.",
    },
    {
        "category": "definitions",
        "question": "What is a Transformer in deep learning?",
        "answer": "A Transformer is a neural network architecture built around self-attention mechanisms that process sequence tokens in parallel and model long-range dependencies.",
    },
    {
        "category": "definitions",
        "question": "What is overfitting?",
        "answer": "Overfitting happens when a model memorizes noise and specific details of the training data, causing strong training performance but poor generalization to unseen validation or test data.",
    },
    {
        "category": "definitions",
        "question": "What is a hash table?",
        "answer": "A hash table is a data structure that maps keys to values using a hash function to compute an array index, offering average O(1) lookup, insertion, and deletion.",
    },
    {
        "category": "explanations",
        "question": "How does causal self-attention work in a decoder-only language model?",
        "answer": "Causal self-attention computes attention scores between queries and keys while masking out future token positions so each token can only attend to itself and preceding tokens.",
    },
    {
        "category": "explanations",
        "question": "Why is KV caching used during autoregressive text generation?",
        "answer": "KV caching stores previously computed key and value tensors across decoding steps so generating the next token only requires projecting the newest token rather than recomputing the entire prefix.",
    },
    {
        "category": "explanations",
        "question": "What is the difference between pretraining and instruction fine-tuning?",
        "answer": "Pretraining teaches a language model general linguistic patterns via next-token prediction on large raw corpora, while instruction fine-tuning adapts it on prompt-response examples to follow user requests.",
    },
    {
        "category": "explanations",
        "question": "How does Rotary Positional Embedding (RoPE) encode position?",
        "answer": "RoPE rotates query and key vectors in 2D subspaces by position-dependent angles so that their dot product naturally depends on their relative distance.",
    },
    {
        "category": "how_to",
        "question": "How do you prevent data leakage when splitting a dataset?",
        "answer": "Clean and deduplicate records before splitting into train, validation, and test partitions, and fit tokenizers or scalers strictly on the training split.",
    },
    {
        "category": "how_to",
        "question": "What steps should you follow before running a large model training job?",
        "answer": "Verify GPU availability, run shape and causal-masking unit tests, confirm a tiny batch can be overfit, run a short throughput pilot, and validate checkpoint save and resume.",
    },
    {
        "category": "factual",
        "question": "What is the time complexity of binary search on a sorted array of n elements?",
        "answer": "Binary search runs in O(log n) worst-case and average-case time because it halves the remaining search interval at each comparison.",
    },
    {
        "category": "factual",
        "question": "What activation function does SwiGLU use?",
        "answer": "SwiGLU applies the SiLU (Swish) activation to a gated linear projection and multiplies it element-wise with a second up-projection.",
    },
    {
        "category": "comparisons",
        "question": "Compare RMSNorm and LayerNorm.",
        "answer": "LayerNorm centers activations by subtracting the mean and scales by standard deviation, whereas RMSNorm omits mean-centering and normalizes only by the root mean square, reducing computation.",
    },
    {
        "category": "comparisons",
        "question": "Compare TCP and UDP.",
        "answer": "TCP is a connection-oriented protocol that guarantees ordered, reliable delivery, while UDP is connectionless with lower overhead and no delivery guarantees.",
    },
]


def create_synthetic_qa(num_examples: int = 500, seed: int = 42) -> List[Dict[str, Any]]:
    """Create clean, fully resolved QA examples with paraphrases for instruction tuning."""
    rng = random.Random(seed)
    concept_defs = [
        ("binary search", "an algorithm that finds a target in a sorted array by halving the search range each step", "divide-and-conquer lookup in sorted data"),
        ("recursion", "a programming technique in which a function calls itself on smaller subproblems until reaching a base case", "solving a problem by breaking it into smaller instances of itself"),
        ("dynamic programming", "an optimization method that stores solutions to overlapping subproblems to avoid redundant computation", "caching subproblem results to speed up recursive solutions"),
        ("HTTP", "a stateless application-layer protocol used to transfer hypertext and API payloads across the web", "the request-response protocol underlying web browsers and APIs"),
        ("SQL index", "a data structure such as a B-tree maintained on table columns to speed up database lookups", "a lookup structure that accelerates database queries"),
        ("cross-entropy loss", "a loss function measuring the divergence between a predicted probability distribution and the true target distribution", "a measure of how well predicted token probabilities match the true next token"),
        ("byte pair encoding", "a subword tokenization algorithm that iteratively merges the most frequent adjacent byte or symbol pairs", "a compression-inspired method for building a subword vocabulary"),
        ("gradient clipping", "a technique that rescales parameter gradients when their norm exceeds a threshold to prevent exploding updates", "capping gradient size to keep training stable"),
    ]

    templates = [
        ("What is {concept}?", "{Concept} is {definition}."),
        ("Define {concept}.", "{Concept} refers to {definition}."),
        ("Explain {concept} in simple terms.", "In simple terms, {concept} is {simple}."),
        ("Give a brief overview of {concept}.", "{Concept} can be summarized as {simple}."),
    ]

    examples: List[Dict[str, Any]] = list(CURATED_QA_BANK)
    while len(examples) < num_examples:
        concept, definition, simple = rng.choice(concept_defs)
        q_tmpl, a_tmpl = rng.choice(templates)
        question = q_tmpl.format(concept=concept)
        answer = a_tmpl.format(
            concept=concept,
            Concept=concept[0].upper() + concept[1:],
            definition=definition,
            simple=simple,
        )
        examples.append({
            "question": question,
            "answer": answer,
            "category": "synthetic_cs",
        })

    return examples[:num_examples]


def load_existing_qa(file_path: str) -> List[Dict[str, Any]]:
    """Load QA data from JSONL across common schemas."""
    examples: List[Dict[str, Any]] = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            if "question" in data and "answer" in data:
                examples.append({"question": data["question"], "answer": data["answer"], "category": data.get("category", "external")})
            elif "instruction" in data and "output" in data:
                prompt = data["instruction"]
                if data.get("input"):
                    prompt = f"{prompt}\n\n{data['input']}"
                examples.append({"question": prompt, "answer": data["output"], "category": data.get("category", "external")})
            elif "prompt" in data and "completion" in data:
                examples.append({"question": data["prompt"], "answer": data["completion"], "category": data.get("category", "external")})
            elif "messages" in data:
                msgs = data["messages"]
                for i in range(len(msgs) - 1):
                    if msgs[i].get("role") == "user" and msgs[i + 1].get("role") == "assistant":
                        examples.append({"question": msgs[i]["content"], "answer": msgs[i + 1]["content"], "category": "external"})
    return examples


def ultrachat_record_to_example(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert an openbmb/UltraChat record (`data`: alternating user/assistant turns) into a chat example."""
    turns = record.get("data")
    if isinstance(turns, list) and len(turns) >= 2:
        messages: List[Dict[str, str]] = []
        for idx in range(0, len(turns) - 1, 2):
            user_text = str(turns[idx] or "").strip()
            assistant_text = str(turns[idx + 1] or "").strip()
            if not user_text or not assistant_text:
                continue
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        if messages:
            return {"messages": messages, "category": "ultrachat"}
    elif isinstance(record.get("messages"), list) and record["messages"]:
        return {"messages": record["messages"], "category": str(record.get("category", "ultrachat"))}
    return None


def load_ultrachat_conversations(
    dataset_name: str = "openbmb/UltraChat",
    split: str = "train",
    max_samples: Optional[int] = 10000,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """Stream multi-turn conversations from openbmb/UltraChat."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError("datasets library required. Install with: pip install datasets") from exc

    print(
        f"Loading instruction dialogues from {dataset_name} "
        f"(split={split}, offset={offset}, max_samples={max_samples})..."
    )
    stream = load_dataset(dataset_name, split=split, streaming=True)
    if offset > 0:
        stream = stream.skip(offset)
    if max_samples is not None and max_samples > 0:
        stream = stream.take(max_samples)

    examples: List[Dict[str, Any]] = []
    for record in stream:
        ex = ultrachat_record_to_example(record)
        if ex is not None:
            examples.append(ex)
    return examples


def deduplicate_qa(examples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Deduplicate single-turn QA or multi-turn message examples."""
    seen = set()
    unique = []
    for ex in examples:
        if "messages" in ex:
            parts = [
                f"{m.get('role', '')}:{str(m.get('content', '')).strip().lower()}"
                for m in ex["messages"]
            ]
            key_str = "||".join(parts)
        else:
            key_str = f"{ex['question'].strip().lower()}||{ex['answer'].strip().lower()}"
        digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            unique.append(ex)
    return unique


def format_for_training(
    examples: List[Dict[str, Any]],
    output_path: str,
    chat_template: str = "chatml",
    system_prompt: str = "You are a helpful assistant.",
):
    """Format QA or multi-turn dialogue examples into ChatML JSONL records."""
    from models.tokenizer import apply_chat_template

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for ex in examples:
            messages: List[Dict[str, str]] = []
            if "messages" in ex:
                existing_msgs = ex["messages"]
                has_system = bool(existing_msgs and existing_msgs[0].get("role") == "system")
                if system_prompt and not has_system:
                    messages.append({"role": "system", "content": system_prompt})
                for msg in existing_msgs:
                    messages.append({"role": str(msg["role"]), "content": str(msg["content"])})
            else:
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": ex["question"]})
                messages.append({"role": "assistant", "content": ex["answer"]})

            text = apply_chat_template(
                messages,
                template=chat_template,
                add_generation_prompt=False,
            )
            f.write(
                json.dumps({
                    "text": text,
                    "messages": messages,
                    "category": ex.get("category", "general"),
                })
                + "\n"
            )


def split_data(
    input_path: str,
    train_path: str,
    val_path: str,
    val_ratio: float = 0.1,
    seed: int = 42,
):
    """Split JSONL file deterministically into train and validation partitions."""
    rng = random.Random(seed)
    with open(input_path, "r", encoding="utf-8") as f:
        lines = [line for line in f if line.strip()]

    rng.shuffle(lines)
    val_size = max(1, int(len(lines) * val_ratio)) if len(lines) > 1 else 0
    val_lines = lines[:val_size]
    train_lines = lines[val_size:]

    with open(train_path, "w", encoding="utf-8") as f:
        f.writelines(train_lines)
    with open(val_path, "w", encoding="utf-8") as f:
        f.writelines(val_lines)

    print(f"Instruction split -> Train: {len(train_lines)} examples, Val: {len(val_lines)} examples")
    return len(train_lines), len(val_lines)


def main():
    parser = argparse.ArgumentParser(description="Prepare instruction tuning data")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory")
    parser.add_argument("--dataset", type=str, default="openbmb/UltraChat", help="Hugging Face dataset name (or 'none' to skip)")
    parser.add_argument("--split", type=str, default="train", help="Hugging Face dataset split")
    parser.add_argument("--max-samples", type=int, default=10000, help="Max dialogues to load from HF dataset")
    parser.add_argument("--offset", type=int, default=0, help="Initial dialogues to skip (for disjoint pretrain/SFT slices)")
    parser.add_argument("--num-synthetic", type=int, default=0, help="Number of synthetic/curated examples")
    parser.add_argument("--input-file", type=str, default=None, help="Optional existing QA JSONL file")
    parser.add_argument("--chat-template", type=str, default="chatml", help="Chat template")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio")
    parser.add_argument("--system-prompt", type=str, default="You are a helpful assistant.", help="System prompt")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--no-dedup", action="store_true", help="Skip deduplication")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_examples: List[Dict[str, Any]] = []
    if args.dataset and args.dataset.lower() != "none" and not args.input_file:
        all_examples.extend(
            load_ultrachat_conversations(
                dataset_name=args.dataset,
                split=args.split,
                max_samples=args.max_samples,
                offset=args.offset,
            )
        )
    if args.num_synthetic > 0:
        all_examples.extend(create_synthetic_qa(args.num_synthetic, seed=args.seed))
    if args.input_file:
        all_examples.extend(load_existing_qa(args.input_file))

    if not args.no_dedup:
        all_examples = deduplicate_qa(all_examples)

    if not all_examples:
        raise ValueError(
            "No examples prepared! Provide --dataset, --num-synthetic > 0, or --input-file."
        )

    combined_path = output_dir / "instruct_combined.jsonl"
    format_for_training(
        all_examples,
        str(combined_path),
        chat_template=args.chat_template,
        system_prompt=args.system_prompt,
    )

    train_path = output_dir / "instruct_train.jsonl"
    val_path = output_dir / "instruct_val.jsonl"
    n_train, n_val = split_data(
        str(combined_path),
        str(train_path),
        str(val_path),
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    metadata = {
        "dataset": args.dataset if (args.dataset and args.dataset.lower() != "none" and not args.input_file) else None,
        "split": args.split,
        "offset": args.offset,
        "max_samples": args.max_samples,
        "chat_template": args.chat_template,
        "system_prompt": args.system_prompt,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "num_train": n_train,
        "num_val": n_val,
        "source_file": args.input_file,
    }
    with open(output_dir / "instruct_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Instruction data preparation complete: {train_path}, {val_path}")


if __name__ == "__main__":
    main()
