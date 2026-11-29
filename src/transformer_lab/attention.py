"""Scaled dot-product attention and multi-head attention (Vaswani et al., 2017, Sec. 3.2)."""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

NEG_INF = -1e9  # finite on purpose: a fully masked row becomes uniform instead of NaN


def scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    mask: Optional[torch.Tensor] = None, dropout: Optional[nn.Module] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """softmax(Q K^T / sqrt(d_k)) V.

    q: (..., T_q, d_k)   k: (..., T_k, d_k)   v: (..., T_k, d_v)
    mask: broadcastable to (..., T_q, T_k), True = keep.
    Returns (output (..., T_q, d_v), weights (..., T_q, T_k)).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)       # (..., T_q, T_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, NEG_INF)
    weights = torch.softmax(scores, dim=-1)                  # rows sum to 1
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention with separate Q/K/V/output projections (all with bias)."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model, self.n_heads, self.d_k = d_model, n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape                                    # (B, T, D) -> (B, H, T, d_k)
        return x.view(B, T, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, query, key, value, mask=None, head_mask=None):
        """query: (B, T_q, D); key/value: (B, T_k, D); mask broadcastable to (B, H, T_q, T_k).
        head_mask: optional (H,) tensor of 0/1 multiplied onto each head's output (for ablation).
        Returns (output (B, T_q, D), weights (B, H, T_q, T_k))."""
        q, k, v = self._split(self.w_q(query)), self._split(self.w_k(key)), self._split(self.w_v(value))
        heads, weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)  # (B,H,T_q,d_k)
        if head_mask is not None:
            heads = heads * head_mask.view(1, -1, 1, 1).to(heads.dtype)
        B, _, T_q, _ = heads.shape
        concat = heads.transpose(1, 2).reshape(B, T_q, self.d_model)   # concatenate heads
        return self.w_o(concat), weights
