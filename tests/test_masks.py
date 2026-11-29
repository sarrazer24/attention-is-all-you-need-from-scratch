import torch
from transformer_lab.attention import scaled_dot_product_attention
from transformer_lab.masking import causal_mask, padding_mask, combine_masks


def test_causal_mask_is_lower_triangular():
    m = causal_mask(4)[0, 0]
    assert torch.equal(m, torch.tril(torch.ones(4, 4, dtype=torch.bool)))


def test_causal_attention_ignores_future_tokens():
    torch.manual_seed(0)
    q = k = v = torch.randn(1, 5, 8)
    out1, w = scaled_dot_product_attention(q, k, v, causal_mask(5)[0])
    assert torch.all(w.triu(1) == 0)
    v2 = v.clone(); v2[:, 4] += 100.0            # change only the last (future) token
    out2, _ = scaled_dot_product_attention(q, k, v2, causal_mask(5)[0])
    assert torch.allclose(out1[:, :4], out2[:, :4])


def test_padding_mask_gives_zero_weight_to_pads():
    tokens = torch.tensor([[5, 6, 0, 0]])
    m = padding_mask(tokens, 0)
    assert m.shape == (1, 1, 1, 4)
    q = k = v = torch.randn(1, 1, 4, 8)
    _, w = scaled_dot_product_attention(q, k, v, m)
    assert torch.all(w[..., 2:] == 0) and torch.allclose(w.sum(-1), torch.ones(1, 1, 4))


def test_combine_masks_is_and():
    c = combine_masks(padding_mask(torch.tensor([[1, 0, 0]]), 0), causal_mask(3))
    assert c.shape == (1, 1, 3, 3) and c[0, 0, 2, 1].item() is False and c[0, 0, 2, 0].item() is True
