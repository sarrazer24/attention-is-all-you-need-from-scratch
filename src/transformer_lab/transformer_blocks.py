"""Encoder and decoder layers. Post-LayerNorm, as in the original paper: LN(x + Sublayer(x))."""
import torch.nn as nn

from .attention import MultiHeadAttention
from .feedforward import FeedForward, LayerNorm


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2 = LayerNorm(d_model), LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        a, w = self.self_attn(x, x, x, src_mask)
        x = self.norm1(x + self.drop(a))
        x = self.norm2(x + self.drop(self.ff(x)))
        return x, w


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.0):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1, self.norm2, self.norm3 = LayerNorm(d_model), LayerNorm(d_model), LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, memory, tgt_mask=None, memory_mask=None):
        a, w_self = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.drop(a))
        c, w_cross = self.cross_attn(x, memory, memory, memory_mask)
        x = self.norm2(x + self.drop(c))
        x = self.norm3(x + self.drop(self.ff(x)))
        return x, w_self, w_cross
