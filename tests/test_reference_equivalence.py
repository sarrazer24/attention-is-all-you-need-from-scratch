"""Compare against PyTorch references. float32 => differences ~1e-6 from summation order; atol=1e-5."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_lab.attention import MultiHeadAttention, scaled_dot_product_attention
from transformer_lab.feedforward import LayerNorm
from transformer_lab.transformer_blocks import EncoderLayer

ATOL = 1e-5


def test_sdpa_matches_torch():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    ours, _ = scaled_dot_product_attention(q, k, v)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v), atol=ATOL)


def test_causal_sdpa_matches_torch():
    q, k, v = (torch.randn(2, 3, 5, 8) for _ in range(3))
    mask = torch.tril(torch.ones(5, 5, dtype=torch.bool))
    ours, _ = scaled_dot_product_attention(q, k, v, mask)
    assert torch.allclose(ours, F.scaled_dot_product_attention(q, k, v, is_causal=True), atol=ATOL)


def copy_mha(ours: MultiHeadAttention, ref: nn.MultiheadAttention):
    with torch.no_grad():
        ref.in_proj_weight.copy_(torch.cat([ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]))
        ref.in_proj_bias.copy_(torch.cat([ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]))
        ref.out_proj.weight.copy_(ours.w_o.weight); ref.out_proj.bias.copy_(ours.w_o.bias)


def test_mha_matches_torch_multihead_attention():
    torch.manual_seed(0)
    ours = MultiHeadAttention(16, 4).eval(); ref = nn.MultiheadAttention(16, 4, batch_first=True).eval()
    copy_mha(ours, ref)
    x = torch.randn(2, 6, 16)
    o1, w1 = ours(x, x, x)
    o2, w2 = ref(x, x, x, need_weights=True, average_attn_weights=False)
    assert torch.allclose(o1, o2, atol=ATOL) and torch.allclose(w1, w2, atol=ATOL)


def test_layernorm_matches_torch():
    x = torch.randn(3, 5, 16) * 4 + 2
    assert torch.allclose(LayerNorm(16)(x), nn.LayerNorm(16)(x), atol=ATOL)


def test_encoder_layer_matches_torch_encoder_layer():
    torch.manual_seed(0)
    ours = EncoderLayer(16, 4, 32).eval()
    ref = nn.TransformerEncoderLayer(16, 4, 32, dropout=0.0, activation="relu", batch_first=True, norm_first=False).eval()
    copy_mha(ours.self_attn, ref.self_attn)
    with torch.no_grad():
        ref.linear1.weight.copy_(ours.ff.w1.weight); ref.linear1.bias.copy_(ours.ff.w1.bias)
        ref.linear2.weight.copy_(ours.ff.w2.weight); ref.linear2.bias.copy_(ours.ff.w2.bias)
        for r, o in [(ref.norm1, ours.norm1), (ref.norm2, ours.norm2)]:
            r.weight.copy_(o.gamma); r.bias.copy_(o.beta)
    x = torch.randn(2, 6, 16)
    assert torch.allclose(ours(x)[0], ref(x), atol=ATOL)
