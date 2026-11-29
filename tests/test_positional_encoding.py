import math
import torch
from transformer_lab.positional_encoding import sinusoidal_encoding


def test_shape_range_and_first_row():
    pe = sinusoidal_encoding(50, 16)
    assert pe.shape == (50, 16) and pe.abs().max() <= 1.0
    assert torch.allclose(pe[0, 0::2], torch.zeros(8)) and torch.allclose(pe[0, 1::2], torch.ones(8))


def test_formula_at_one_entry():
    pe = sinusoidal_encoding(10, 8)
    assert abs(pe[3, 2].item() - math.sin(3 / 10000 ** (2 / 8))) < 1e-6
    assert abs(pe[3, 3].item() - math.cos(3 / 10000 ** (2 / 8))) < 1e-6


def test_positions_are_distinct():
    pe = sinusoidal_encoding(30, 16)
    assert torch.cdist(pe, pe).fill_diagonal_(1.0).min() > 1e-3
