"""Tests for data preparation, tokenizer training, checkpoint conversion, and evaluation."""

import json
from pathlib import Path

import torch
from datasets import Dataset

from models.architecture import GPT, ModelConfig
from models.data import PretrainingDataset, create_dataloader
from models.data.prepare_instruction import (
    create_synthetic_qa,
    deduplicate_qa,
    format_for_training,
    split_data,
    ultrachat_record_to_example,
)
from models.data.prepare_pretraining import extract_text_from_ultrachat, prepare_pretraining_corpus
from models.evaluation.evaluate_qa import QAExample, evaluate_qa, run_qa_evaluation
from models.evaluation.perplexity import compute_perplexity
from models.inference import GenerationConfig
from models.tokenizer.train_tokenizer import train_tokenizer
from scripts.convert_checkpoint import convert_checkpoint
from scripts.count_parameters import count_model_parameters
from scripts.run_on_kaggle import prepare_kaggle_kernel_dir


def test_end_to_end_data_prep_and_eval(tmp_path: Path):
    # 1. Pretraining corpus prep (dedup + split before tokenizing + metadata)
    docs = [
        f"Article {i}: Binary search and transformer attention mechanisms enable fast processing of sequences in machine learning systems."
        for i in range(30)
    ]
    # Add an exact duplicate to verify deduplication
    docs.append(docs[0])

    prep_dir = tmp_path / "prep"
    meta = prepare_pretraining_corpus(
        docs=docs,
        output_dir=prep_dir,
        vocab_size=320,
        block_size=16,
        val_ratio=0.1,
        test_ratio=0.1,
        min_length=20,
    )
    assert meta["documents"]["total_unique"] == 30
    assert (prep_dir / "train.bin").exists()
    assert (prep_dir / "val.bin").exists()
    assert (prep_dir / "tokenizer/tokenizer.json").exists()
    assert (prep_dir / "dataset_metadata.json").exists()

    # 2. Standalone train_tokenizer from .txt directory
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "sample.txt").write_text("\n".join(docs[:10]), encoding="utf-8")
    tok_out = tmp_path / "tok2"
    tok = train_tokenizer(data_dir=raw_dir, output_dir=tok_out, vocab_size=320, min_frequency=1, show_progress=False)
    assert (tok_out / "metadata.json").exists()
    assert len(tok) <= 320

    # 3. Instruction data prep (no unresolved placeholders)
    qa = create_synthetic_qa(num_examples=40, seed=42)
    for item in qa:
        assert "{" not in item["question"] and "}" not in item["question"]
        assert "{" not in item["answer"] and "}" not in item["answer"]

    unique_qa = deduplicate_qa(qa)
    assert len(unique_qa) > 10
    combined_jsonl = tmp_path / "combined.jsonl"
    format_for_training(unique_qa, str(combined_jsonl))
    n_train, n_val = split_data(str(combined_jsonl), str(tmp_path / "inst_train.jsonl"), str(tmp_path / "inst_val.jsonl"), val_ratio=0.2)
    assert n_train > 0 and n_val > 0

    # 4. Checkpoint conversion + registry update
    model_cfg = ModelConfig(
        name="tiny_convert",
        vocab_size=len(tok),
        context_length=128,
        n_layers=2,
        d_model=32,
        n_heads=4,
        head_dim=8,
        intermediate_size=64,
    )
    model = GPT(model_cfg)
    raw_ckpt = tmp_path / "ckpt_step_10.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.save_pretrained(str(raw_ckpt), optimizer=opt, step=10)

    inf_path = tmp_path / "artifacts/gpt-base/model.pt"
    reg_path = tmp_path / "artifacts/model_registry.json"
    conv_meta = convert_checkpoint(
        input_path=raw_ckpt,
        output_path=inf_path,
        dtype="float32",
        model_id="gpt-base",
        tokenizer_path=str(tok_out),
        registry_path=reg_path,
    )
    assert inf_path.exists()
    assert reg_path.exists()
    assert conv_meta["parameter_count"] == model.num_parameters()
    saved_ckpt = torch.load(inf_path, map_location="cpu", weights_only=False)
    assert "optimizer" not in saved_ckpt

    # 5. Parameter counter
    counted = count_model_parameters(checkpoint_path=str(inf_path))
    assert counted["total_parameters"] == model.num_parameters()

    # 6. Perplexity & QA evaluation
    val_ds = PretrainingDataset(str(prep_dir / "val.bin"), block_size=16)
    if len(val_ds) > 0:
        val_loader = create_dataloader(val_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=False, drop_last=False)
        ppl_res = compute_perplexity(model, val_loader, device=torch.device("cpu"), max_batches=2, dtype=torch.float32)
        assert ppl_res.perplexity > 0

    qa_scores = evaluate_qa(["Paris", "42"], ["Paris", "40"], questions=["Capital?", "Num?"])
    assert qa_scores["aggregate"]["exact_match"] == 0.5

    qa_res = run_qa_evaluation(
        model,
        tok,
        [QAExample(question="What is binary search?", answer="fast search", category="cs")],
        GenerationConfig(max_new_tokens=6, temperature=0.0, top_k=0, top_p=1.0),
        device=torch.device("cpu"),
    )
    assert "aggregate" in qa_res and "cs" in qa_res["by_category"]


def test_ultrachat_formatting_and_kaggle_bundle(tmp_path: Path):
    # 1. Pretraining text extraction from openbmb/UltraChat schema
    ds_dir = tmp_path / "ultrachat_ds"
    ds = Dataset.from_list([
        {
            "id": "0",
            "data": [
                "How does attention work in a Transformer model?" + " " * 20 + "Explain clearly.",
                "Self-attention computes similarity scores between queries and keys across all prior tokens and aggregates values.",
                "Why is causal masking needed?",
                "Causal masking blocks future token positions so next-token prediction cannot cheat.",
            ],
        }
    ])
    ds.save_to_disk(str(ds_dir))
    extracted = list(extract_text_from_ultrachat(str(ds_dir)))
    assert len(extracted) == 1
    assert "Self-attention computes similarity scores" in extracted[0]
    assert "Causal masking blocks future token positions" in extracted[0]

    # 2. Instruction multi-turn conversion + dedup + ChatML formatting
    ex = ultrachat_record_to_example(ds[0])
    assert ex is not None
    assert len(ex["messages"]) == 4
    assert ex["messages"][0]["role"] == "user"
    assert ex["messages"][1]["role"] == "assistant"
    deduped = deduplicate_qa([ex, ex])
    assert len(deduped) == 1

    inst_jsonl = tmp_path / "ultrachat_inst.jsonl"
    format_for_training(deduped, str(inst_jsonl), chat_template="chatml")
    row = json.loads(inst_jsonl.read_text(encoding="utf-8").strip())
    assert "<|user|>" in row["text"] and "<|assistant|>" in row["text"]
    assert len(row["messages"]) == 5  # system + 4 turns

    # 3. Kaggle GPU runner bundle generation
    build_dir = tmp_path / "kaggle_build"
    meta = prepare_kaggle_kernel_dir(
        build_dir=build_dir,
        username="testuser",
        slug="llm-studio-150m-train",
        title="Test Run",
        accelerator="NvidiaTeslaT4",
        source_mode="local",
        stage="all",
        max_pretrain_samples=100,
        max_instruct_samples=50,
        repo_url="https://github.com/Dev-OSAbhi/Ben-My-custom-LLM.git",
        branch="main",
    )
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert (build_dir / "kernel-metadata.json").exists()
    entrypoint = (build_dir / "kaggle_entrypoint.py").read_text(encoding="utf-8")
    assert "openbmb/UltraChat" in entrypoint
    assert "BUNDLE_B64" in entrypoint
    assert entrypoint.index("convert_checkpoint.py") < entrypoint.index("evaluate.py")

    # 4. Resume bundle from previous Kaggle kernel (including URL download fallback)
    resume_dir = tmp_path / "kaggle_resume"
    resume_meta = prepare_kaggle_kernel_dir(
        build_dir=resume_dir,
        username="testuser",
        slug="llm-studio-150m-resume",
        title="LLM Studio 150M Resume",
        accelerator="NvidiaTeslaT4",
        source_mode="local",
        stage="all",
        max_pretrain_samples=100,
        max_instruct_samples=50,
        repo_url="https://github.com/Dev-OSAbhi/Ben-My-custom-LLM.git",
        branch="main",
        resume_from_kernel="testuser/llm-studio-150m-training",
        resume_download_urls={"data/train.bin": "https://example.com/train.bin"},
    )
    assert resume_meta["kernel_sources"] == ["testuser/llm-studio-150m-training"]
    resume_entry = (resume_dir / "kaggle_entrypoint.py").read_text(encoding="utf-8")
    compile(resume_entry, "kaggle_entrypoint.py", "exec")
    assert "hydrate_from_previous_kernel" in resume_entry
    assert "RESUME_DOWNLOAD_URLS" in resume_entry
    assert "https://example.com/train.bin" in resume_entry
    assert "--resume" in resume_entry
    assert "prepare_pretraining.py" not in resume_entry
