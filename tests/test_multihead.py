import torch
from transformer_lab.ablation import permute_heads
from transformer_lab.attention import MultiHeadAttention, scaled_dot_product_attention


def test_per_head_loop_equals_vectorised():
    torch.manual_seed(0)
    m = MultiHeadAttention(16, 4).eval(); x = torch.randn(2, 5, 16); dk = 4
    q, k, v = m.w_q(x), m.w_k(x), m.w_v(x)
    heads = [scaled_dot_product_attention(q[..., h*dk:(h+1)*dk], k[..., h*dk:(h+1)*dk], v[..., h*dk:(h+1)*dk])[0] for h in range(4)]
    manual = m.w_o(torch.cat(heads, -1))
    assert torch.allclose(manual, m(x, x, x)[0], atol=1e-6)


def test_parameter_count_independent_of_number_of_heads():
    counts = {sum(p.numel() for p in MultiHeadAttention(64, h).parameters()) for h in (1, 2, 4, 8)}
    assert len(counts) == 1


def test_head_permutation_symmetry():
    torch.manual_seed(0)
    m = MultiHeadAttention(16, 4).eval(); x = torch.randn(2, 5, 16)
    perm = [2, 0, 3, 1]; m2 = permute_heads(m, perm).eval()
    o1, w1 = m(x, x, x); o2, w2 = m2(x, x, x)
    assert torch.allclose(o1, o2, atol=1e-6)
    assert torch.allclose(w2, w1[:, perm], atol=1e-6)
