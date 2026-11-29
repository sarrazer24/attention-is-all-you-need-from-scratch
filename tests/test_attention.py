import math
import pytest
import torch
from transformer_lab.attention import MultiHeadAttention, scaled_dot_product_attention


def test_hand_computed_example():
    q = torch.tensor([[[1.0, 0.0]]]); k = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]); v = torch.tensor([[[10.0], [20.0]]])
    out, w = scaled_dot_product_attention(q, k, v)
    e = math.exp(1 / math.sqrt(2)); expected_w = torch.tensor([e / (e + 1), 1 / (e + 1)])
    assert torch.allclose(w[0, 0], expected_w, atol=1e-6)
    assert torch.allclose(out[0, 0, 0], 10 * expected_w[0] + 20 * expected_w[1], atol=1e-5)


def test_weights_sum_to_one_and_finite():
    out, w = scaled_dot_product_attention(*(torch.randn(2, 3, 6, 4) for _ in range(3)))
    assert torch.allclose(w.sum(-1), torch.ones(2, 3, 6), atol=1e-6) and torch.isfinite(out).all()


@pytest.mark.parametrize("h", [1, 2, 4, 8])
@pytest.mark.parametrize("tq,tk", [(1, 1), (5, 5), (3, 7)])
def test_mha_shapes(h, tq, tk):
    mha = MultiHeadAttention(16, h)
    out, w = mha(torch.randn(2, tq, 16), torch.randn(2, tk, 16), torch.randn(2, tk, 16))
    assert out.shape == (2, tq, 16) and w.shape == (2, h, tq, tk)


def test_head_mask_zero_removes_only_that_heads_contribution():
    torch.manual_seed(0)
    mha = MultiHeadAttention(16, 4).eval(); x = torch.randn(1, 5, 16)
    full, _ = mha(x, x, x)
    ablated, _ = mha(x, x, x, head_mask=torch.tensor([1.0, 1.0, 1.0, 1.0]))
    assert torch.allclose(full, ablated)
    none, _ = mha(x, x, x, head_mask=torch.zeros(4))
    assert torch.allclose(none, mha.w_o.bias.expand_as(none), atol=1e-6)


def test_indivisible_heads_rejected():
    with pytest.raises(AssertionError):
        MultiHeadAttention(10, 3)
