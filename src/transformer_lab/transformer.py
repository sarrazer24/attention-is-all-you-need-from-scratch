"""Full encoder-decoder Transformer (Vaswani et al., 2017), small and configurable.

Deviations from the paper (deliberate, documented): separate source/target embeddings with no
weight tying, learned output projection, LayerNorm eps=1e-5, Xavier-uniform init on all matrices.
"""
import torch
import torch.nn as nn

from .embeddings import Embedding
from .masking import causal_mask, combine_masks, padding_mask
from .transformer_blocks import DecoderLayer, EncoderLayer


class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                 dropout=0.0, max_len=128, pad_idx=0, use_positional_encoding=True):
        super().__init__()
        self.pad_idx = pad_idx
        self.src_emb = Embedding(src_vocab, d_model, max_len, dropout, use_positional_encoding, pad_idx)
        self.tgt_emb = Embedding(tgt_vocab, d_model, max_len, dropout, use_positional_encoding, pad_idx)
        self.enc_layers = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.dec_layers = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)])
        self.out = nn.Linear(d_model, tgt_vocab)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        with torch.no_grad():                       # Xavier overwrote the zero pad rows; restore them
            self.src_emb.tok.weight[pad_idx].zero_()
            self.tgt_emb.tok.weight[pad_idx].zero_()

    def encode(self, src):
        mask = padding_mask(src, self.pad_idx)
        x, enc_w = self.src_emb(src), []
        for layer in self.enc_layers:
            x, w = layer(x, mask)
            enc_w.append(w)
        return x, mask, enc_w

    def forward(self, src, tgt_in, return_attention=False):
        """src: (B, S) ints; tgt_in: (B, T) ints (target shifted right). Returns logits (B, T, V)."""
        memory, src_mask, enc_w = self.encode(src)
        tgt_mask = combine_masks(padding_mask(tgt_in, self.pad_idx), causal_mask(tgt_in.size(1), tgt_in.device))
        x, self_w, cross_w = self.tgt_emb(tgt_in), [], []
        for layer in self.dec_layers:
            x, ws, wc = layer(x, memory, tgt_mask, src_mask)
            self_w.append(ws); cross_w.append(wc)
        logits = self.out(x)
        if return_attention:
            return logits, {"encoder": enc_w, "decoder_self": self_w, "decoder_cross": cross_w}
        return logits