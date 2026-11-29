"""Token embedding (scaled by sqrt(d_model)) plus optional sinusoidal positions."""
import math
import torch
import torch.nn as nn

from .positional_encoding import sinusoidal_encoding


class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model, max_len, dropout=0.0, use_positional_encoding=True, pad_idx=None):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.scale = math.sqrt(d_model)
        self.use_pe = use_positional_encoding
        self.register_buffer("pe", sinusoidal_encoding(max_len, d_model), persistent=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:   # (B, T) -> (B, T, D)
        x = self.tok(tokens) * self.scale
        if self.use_pe:
            x = x + self.pe[: tokens.size(1)]
        return self.dropout(x)
