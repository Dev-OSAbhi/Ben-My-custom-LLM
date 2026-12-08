# Contributing to LLM Studio

Thank you for contributing to LLM Studio!

## Core Project Rules

1. **From-scratch weights only**: Never load pretrained weights from Hugging Face or external LLMs. All Transformer checkpoints must initialize randomly and train via this repository's pipeline.
2. **Tokenizer-model pairing**: Always keep each model checkpoint paired with its matching tokenizer artifacts.
3. **Honest benchmarks**: Only report measured parameter counts, latencies, throughput, and evaluation metrics.

## Local Setup

```bash
# Python dependencies
pip install -r models/requirements.txt -r backend/requirements.txt

# Frontend dependencies
cd frontend && npm ci
```

## Checks Before Submitting a PR

```bash
# Python unit & integration tests
pytest -v

# Python lint, formatting, and types
ruff check models backend scripts benchmarks tests
black --check models backend scripts benchmarks tests
mypy models backend

# Frontend lint, typecheck, tests, and build
cd frontend
npm run lint
npm run typecheck
npm test
npm run build
```
