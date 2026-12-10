"""Architecture unit tests for decoder-only Transformer (GPT)."""

from pathlib import Path

import pytest
import torch

from models.architecture import (
    GPT,
    CausalSelfAttention,
    ModelConfig,
    RMSNorm,
    RoPE,
)


def make_tiny_config(**overrides) -> ModelConfig:
    defaults = dict(
        name="tiny_test",
        vocab_size=128,
        context_length=64,
        n_layers=2,
        d_model=64,
        n_heads=4,
        head_dim=16,
        intermediate_size=128,
        tie_embeddings=True,
        attention_dropout=0.0,
        residual_dropout=0.0,
        embd_pdrop=0.0,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


def test_model_config_validation_and_yaml():
    cfg = make_tiny_config()
    assert cfg.n_params > 0

    with pytest.raises(AssertionError):
        make_tiny_config(d_model=65, n_heads=4, head_dim=16)

    with pytest.raises(AssertionError):
        make_tiny_config(n_layers=0)

    repo_root = Path(__file__).resolve().parent.parent
    cfg_150m = ModelConfig.from_yaml(str(repo_root / "models/configs/gpt_base_150m.yaml"))
    assert cfg_150m.n_layers == 20
    assert cfg_150m.d_model == 768
    assert cfg_150m.n_heads == 12


def test_rmsnorm_against_reference():
    torch.manual_seed(0)
    dim = 16
    norm = RMSNorm(dim, eps=1e-6)
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, dim))

    x = torch.randn(2, 5, dim)
    out = norm(x)

    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True) + 1e-6)
    ref = (x.float() / rms) * norm.weight.float()

    assert out.shape == x.shape
    assert torch.allclose(out, ref, atol=1e-6)


def test_rope_norm_preservation_and_offsets():
    torch.manual_seed(0)
    rope = RoPE(head_dim=16, max_seq_len=64)
    q = torch.randn(2, 10, 4, 16)
    k = torch.randn(2, 10, 4, 16)

    q_rot, k_rot = rope(q, k)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape

    # RoPE is an orthogonal rotation: vector norms must be preserved
    assert torch.allclose(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_rot.norm(dim=-1), k.norm(dim=-1), atol=1e-5)

    # Incremental offset parity: rotating slice [4:7] with offset=4 matches full [0:10] slice
    q_slice, k_slice = rope(q[:, 4:7], k[:, 4:7], offset=4)
    assert torch.allclose(q_slice, q_rot[:, 4:7], atol=1e-5)
    assert torch.allclose(k_slice, k_rot[:, 4:7], atol=1e-5)


def test_causal_attention_sdpa_vs_manual_and_masking():
    torch.manual_seed(42)
    attn_sdpa = CausalSelfAttention(d_model=32, n_heads=4, head_dim=8, max_seq_len=32, use_sdpa=True)
    attn_manual = CausalSelfAttention(d_model=32, n_heads=4, head_dim=8, max_seq_len=32, use_sdpa=False)
    attn_manual.load_state_dict(attn_sdpa.state_dict())
    attn_sdpa.eval()
    attn_manual.eval()

    x = torch.randn(2, 12, 32)
    out_sdpa, _ = attn_sdpa(x)
    out_manual, _ = attn_manual(x)
    assert out_sdpa.shape == x.shape
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)

    # Causal property: changing future tokens (> pos) must not change output at <= pos
    x_perturbed = x.clone()
    x_perturbed[:, 7:, :] += 10.0
    out_perturbed, _ = attn_sdpa(x_perturbed)
    assert torch.allclose(out_sdpa[:, :7, :], out_perturbed[:, :7, :], atol=1e-5)


def test_gpt_shapes_causal_mask_gradients_and_weight_tying():
    torch.manual_seed(7)
    cfg = make_tiny_config(tie_embeddings=True)
    model = GPT(cfg)
    model.eval()

    # Weight tying check
    assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
    assert model.num_parameters() > 0

    input_ids = torch.randint(0, cfg.vocab_size, (2, 16))
    out = model(input_ids)
    logits = out["logits"]
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert not torch.isnan(logits).any()
    assert not torch.isinf(logits).any()

    # Causal masking on full model
    perturbed = input_ids.clone()
    perturbed[:, 8:] = (perturbed[:, 8:] + 1) % cfg.vocab_size
    out_perturbed = model(perturbed)
    assert torch.allclose(logits[:, :8, :], out_perturbed["logits"][:, :8, :], atol=1e-5)

    # Gradient propagation through all parameters
    model.train()
    loss, _ = model.compute_loss(input_ids)
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"


def test_gpt_untied_and_save_load_parity(tmp_path: Path):
    cfg = make_tiny_config(tie_embeddings=False)
    model = GPT(cfg)
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight

    model.eval()
    x = torch.randint(0, cfg.vocab_size, (1, 10))
    with torch.no_grad():
        logits_before = model(x)["logits"]

    ckpt_path = tmp_path / "model.pt"
    model.save_inference_model(str(ckpt_path))
    reloaded = GPT.from_pretrained(str(ckpt_path))
    reloaded.eval()
    with torch.no_grad():
        logits_after = reloaded(x)["logits"]

    assert torch.allclose(logits_before, logits_after, atol=1e-6)


def test_gpt_tiny_batch_overfit():
    torch.manual_seed(123)
    cfg = make_tiny_config(n_layers=2, d_model=64, n_heads=4, head_dim=16, intermediate_size=128)
    model = GPT(cfg)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    batch = torch.randint(0, cfg.vocab_size, (2, 24))
    initial_loss = None
    final_loss = None

    for step in range(40):
        optimizer.zero_grad()
        loss, _ = model.compute_loss(batch)
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    assert final_loss < initial_loss * 0.25, f"Model failed to overfit: {initial_loss} -> {final_loss}"
