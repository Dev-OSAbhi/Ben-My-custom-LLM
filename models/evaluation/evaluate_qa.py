"""Question-answering evaluation utilities."""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch


@dataclass
class QAExample:
    """A single QA evaluation example."""
    question: str
    answer: str
    category: Optional[str] = None
    difficulty: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class QAEvaluationResult:
    """Result of QA evaluation."""
    question: str
    predicted_answer: str
    expected_answer: str
    score: float
    category: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


def normalize_answer(text: str) -> str:
    """Normalize answer for comparison."""
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', '', text)
    # Remove articles
    text = re.sub(r'\b(a|an|the)\b', ' ', text)
    # Fix whitespace
    text = ' '.join(text.split())
    return text


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Compute exact match score."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def f1_score(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 score."""
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 0.0

    common = set(pred_tokens) & set(gt_tokens)
    if not common:
        return 0.0

    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gt_tokens)

    return 2 * precision * recall / (precision + recall)


def contains_answer(prediction: str, ground_truth: str) -> float:
    """Check if prediction contains the ground truth answer."""
    pred_norm = normalize_answer(prediction)
    gt_norm = normalize_answer(ground_truth)
    return float(gt_norm in pred_norm)


def evaluate_qa(
    predictions: List[str],
    ground_truths: List[str],
    questions: Optional[List[str]] = None,
    metrics: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate QA predictions.

    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers
        questions: Optional list of questions
        metrics: List of metrics to compute (exact_match, f1, contains)

    Returns:
        Dictionary with evaluation results
    """
    if metrics is None:
        metrics = ["exact_match", "f1", "contains"]

    results = []
    scores: Dict[str, List[float]] = {metric: [] for metric in metrics}

    for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
        example_result: Dict[str, Any] = {
            "prediction": pred,
            "ground_truth": gt,
        }

        if questions:
            example_result["question"] = questions[i]

        for metric in metrics:
            if metric == "exact_match":
                score = exact_match_score(pred, gt)
            elif metric == "f1":
                score = f1_score(pred, gt)
            elif metric == "contains":
                score = contains_answer(pred, gt)
            else:
                score = 0.0

            example_result[metric] = score
            scores[metric].append(score)

        results.append(example_result)

    # Aggregate scores
    aggregate = {}
    for metric, vals in scores.items():
        aggregate[metric] = sum(vals) / len(vals) if vals else 0.0

    return {
        "aggregate": aggregate,
        "per_example": results,
        "num_examples": len(predictions),
    }


def load_qa_dataset(file_path: str) -> List[QAExample]:
    """Load QA dataset from JSONL file."""
    examples = []

    with open(file_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            # Handle different formats
            if "question" in data and "answer" in data:
                examples.append(QAExample(
                    question=data["question"],
                    answer=data["answer"],
                    category=data.get("category"),
                    difficulty=data.get("difficulty"),
                    metadata=data.get("metadata"),
                ))
            elif "instruction" in data and "output" in data:
                examples.append(QAExample(
                    question=data["instruction"],
                    answer=data["output"],
                    category=data.get("category"),
                    difficulty=data.get("difficulty"),
                    metadata=data.get("metadata"),
                ))

    return examples


def run_qa_evaluation(
    model,
    tokenizer,
    qa_examples: List[QAExample],
    generation_config,
    device,
    chat_template: str = "chatml",
    system_prompt: str = "You are a helpful assistant.",
) -> Dict[str, Any]:
    """
    Run QA evaluation on a model.

    Args:
        model: Language model
        tokenizer: Tokenizer
        qa_examples: List of QAExample objects
        generation_config: Generation configuration
        device: Device
        chat_template: Chat template to use
        system_prompt: System prompt

    Returns:
        Evaluation results
    """
    from models.tokenizer import apply_chat_template

    model.eval()
    predictions = []
    ground_truths = []
    questions = []

    for ex in qa_examples:
        # Format as chat
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": ex.question})

        prompt = apply_chat_template(
            messages,
            template=chat_template,
            add_generation_prompt=True,
        )

        # Generate
        input_ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        input_ids = input_ids.to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=generation_config.max_new_tokens,
                temperature=generation_config.temperature,
                top_k=generation_config.top_k,
                top_p=generation_config.top_p,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Extract answer
        new_tokens = output_ids[0, input_ids.size(1):]
        predicted = tokenizer.decode(new_tokens.tolist(), skip_special_tokens=True)

        predictions.append(predicted)
        ground_truths.append(ex.answer)
        questions.append(ex.question)

    # Evaluate
    results = evaluate_qa(predictions, ground_truths, questions)

    # Add category breakdown if available
    categories: Dict[str, Dict[str, List[str]]] = {}
    for i, ex in enumerate(qa_examples):
        cat = ex.category or "uncategorized"
        if cat not in categories:
            categories[cat] = {"predictions": [], "ground_truths": [], "questions": []}
        categories[cat]["predictions"].append(predictions[i])
        categories[cat]["ground_truths"].append(ground_truths[i])
        categories[cat]["questions"].append(questions[i])

    category_results = {}
    for cat, data in categories.items():
        category_results[cat] = evaluate_qa(
            data["predictions"], data["ground_truths"], data["questions"]
        )

    results["by_category"] = category_results

    return results


def create_qa_eval_set(
    output_path: str,
    num_examples: int = 100,
) -> List[QAExample]:
    """Create a standard QA evaluation set."""

    # Common knowledge questions
    qa_pairs = [
        # Science
        ("What is the speed of light in vacuum?", "299,792,458 meters per second"),
        ("What is the chemical symbol for gold?", "Au"),
        ("How many planets are in our solar system?", "Eight"),
        ("What is the largest organ in the human body?", "The skin"),
        ("What is photosynthesis?", "The process by which plants convert sunlight, water, and carbon dioxide into oxygen and glucose"),

        # Geography
        ("What is the capital of France?", "Paris"),
        ("Which country has the largest population?", "China (or India, depending on current data)"),
        ("What is the longest river in the world?", "The Nile River"),
        ("What is the highest mountain on Earth?", "Mount Everest"),
        ("Which ocean is the largest?", "The Pacific Ocean"),

        # History
        ("When did World War II end?", "1945"),
        ("Who was the first person to walk on the moon?", "Neil Armstrong"),
        ("What year did the Berlin Wall fall?", "1989"),
        ("Who wrote the Declaration of Independence?", "Thomas Jefferson"),
        ("When was the Magna Carta signed?", "1215"),

        # Technology
        ("What does CPU stand for?", "Central Processing Unit"),
        ("What is the internet?", "A global network of interconnected computers"),
        ("What is a blockchain?", "A distributed ledger technology that records transactions across multiple computers"),
        ("What does AI stand for?", "Artificial Intelligence"),
        ("What is machine learning?", "A subset of AI that enables systems to learn from data without explicit programming"),

        # Math
        ("What is the value of pi to 5 decimal places?", "3.14159"),
        ("What is the Pythagorean theorem?", "a² + b² = c² for a right triangle"),
        ("What is 17 * 24?", "408"),
        ("What is the square root of 144?", "12"),
        ("What is the derivative of x²?", "2x"),
    ]

    examples = []
    for i, (q, a) in enumerate(qa_pairs[:num_examples]):
        category = "general"
        if i < 5:
            category = "science"
        elif i < 10:
            category = "geography"
        elif i < 15:
            category = "history"
        elif i < 20:
            category = "technology"
        elif i < 25:
            category = "math"

        examples.append(QAExample(
            question=q,
            answer=a,
            category=category,
        ))

    # Save to file
    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps({
                "question": ex.question,
                "answer": ex.answer,
                "category": ex.category,
            }) + "\n")

    return examples


def main():
    import argparse

    import torch

    from models.inference import GenerationConfig, InferenceEngine

    parser = argparse.ArgumentParser(description="Evaluate model on held-out QA set")
    parser.add_argument("--model-path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--tokenizer-path", type=str, default="artifacts/tokenizer", help="Tokenizer dir")
    parser.add_argument("--config", type=str, default="models/configs/gpt_instruct_150m.yaml", help="Model config")
    parser.add_argument("--data-dir", type=str, default="data/eval", help="Directory containing qa_eval.jsonl")
    parser.add_argument("--eval-file", type=str, default=None, help="Explicit QA JSONL file")
    parser.add_argument("--output-dir", type=str, default="results", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=4, help="Unused batch compatibility flag")
    parser.add_argument("--max-samples", type=int, default=100, help="Max QA examples to evaluate")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Max tokens per answer")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    engine = InferenceEngine.from_checkpoint(args.model_path, args.tokenizer_path, device=device)

    eval_file = Path(args.eval_file) if args.eval_file else Path(args.data_dir) / "qa_eval.jsonl"
    if eval_file.exists():
        examples = load_qa_dataset(str(eval_file))[: args.max_samples]
    else:
        eval_file.parent.mkdir(parents=True, exist_ok=True)
        examples = create_qa_eval_set(str(eval_file), num_examples=min(args.max_samples, 25))

    gen_cfg = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,
        top_k=0,
        top_p=1.0,
        eos_token_id=engine.tokenizer.eos_token_id,
    )
    results = run_qa_evaluation(engine.model, engine.tokenizer, examples, gen_cfg, device=engine.device)

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    with open(output_path / "qa_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("QA Evaluation Aggregate:", json.dumps(results["aggregate"], indent=2))


if __name__ == "__main__":
    main()
