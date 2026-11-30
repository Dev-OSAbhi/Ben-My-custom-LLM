"""Evaluation module."""

from .evaluate_qa import (
    QAEvaluationResult,
    QAExample,
    contains_answer,
    create_qa_eval_set,
    evaluate_qa,
    exact_match_score,
    f1_score,
    load_qa_dataset,
    normalize_answer,
    run_qa_evaluation,
)
from .perplexity import (
    EvaluationResult,
    compare_models,
    compute_perplexity,
    evaluate_generation,
    run_evaluation_suite,
)
from .sample_prompts import (
    CHAT_PROMPTS,
    EDGE_CASE_PROMPTS,
    EVALUATION_PROMPTS,
    SAFETY_PROMPTS,
    get_chat_prompts,
    get_evaluation_prompts,
    get_safety_prompts,
)

__all__ = [
    # Perplexity
    "compute_perplexity",
    "evaluate_generation",
    "run_evaluation_suite",
    "compare_models",
    "EvaluationResult",
    # QA Evaluation
    "evaluate_qa",
    "load_qa_dataset",
    "run_qa_evaluation",
    "create_qa_eval_set",
    "QAExample",
    "QAEvaluationResult",
    "exact_match_score",
    "f1_score",
    "contains_answer",
    "normalize_answer",
    # Sample Prompts
    "EVALUATION_PROMPTS",
    "EDGE_CASE_PROMPTS",
    "CHAT_PROMPTS",
    "SAFETY_PROMPTS",
    "get_evaluation_prompts",
    "get_chat_prompts",
    "get_safety_prompts",
]
