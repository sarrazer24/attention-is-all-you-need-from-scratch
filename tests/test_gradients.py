import torch
import torch.nn.functional as F
from transformer_lab.transformer import Transformer


def test_all_parameters_receive_finite_gradients():
    torch.manual_seed(0)
    m = Transformer(12, 12, 16, 2, 2, 32, dropout=0.1)
    src, tgt = torch.randint(1, 12, (4, 5)), torch.randint(1, 12, (4, 5))
    loss = F.cross_entropy(m(src, tgt).reshape(-1, 12), tgt.reshape(-1))
    loss.backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    m = Transformer(10, 10, 32, 4, 2, 64)
    src = torch.randint(1, 10, (8, 5)); tgt = src.flip(1)
    tgt_in = torch.cat([torch.ones(8, 1, dtype=torch.long), tgt[:, :-1]], 1)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = F.cross_entropy(m(src, tgt_in).reshape(-1, 10), tgt.reshape(-1))
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.3 * first
