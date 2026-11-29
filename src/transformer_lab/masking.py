"""Attention masks. Convention everywhere in this repo: True = position may be attended to."""
import torch


def padding_mask(tokens: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """tokens: (B, S) -> (B, 1, 1, S). False at padded key positions."""
    return (tokens != pad_idx)[:, None, None, :]


def causal_mask(size: int, device=None) -> torch.Tensor:
    """(1, 1, T, T) lower-triangular: query i may attend to keys j <= i."""
    return torch.tril(torch.ones(size, size, dtype=torch.bool, device=device))[None, None]


def combine_masks(*masks: torch.Tensor) -> torch.Tensor:
    """Logical AND of broadcastable boolean masks."""
    out = masks[0]
    for m in masks[1:]:
        out = out & m
    return out
