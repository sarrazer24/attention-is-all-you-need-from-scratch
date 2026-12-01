"""Head utilities. (Ablation experiments will extend this module; for now: head permutation.)"""
import copy
from typing import Sequence

import torch

from .attention import MultiHeadAttention


def permute_heads(mha: MultiHeadAttention, perm: Sequence[int]) -> MultiHeadAttention:
    """Return a copy of `mha` whose head j is the original head perm[j].

    Rows of W_q/W_k/W_v (and their biases) and the matching columns of W_o are reordered together,
    so the layer computes exactly the same function; only the head labels change.
    """
    dk = mha.d_k
    idx = torch.cat([torch.arange(p * dk, (p + 1) * dk) for p in perm])
    new = copy.deepcopy(mha)
    with torch.no_grad():
        for name in ("w_q", "w_k", "w_v"):
            src, dst = getattr(mha, name), getattr(new, name)
            dst.weight.copy_(src.weight[idx]); dst.bias.copy_(src.bias[idx])
        new.w_o.weight.copy_(mha.w_o.weight[:, idx])
    return new
