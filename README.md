# Attention Is All You Need, from scratch: a small research and interpretability lab

An **implementation and exploratory experimental study** inspired by *Attention Is All You Need*
(Vaswani et al., 2017, arXiv:1706.03762). It does not reproduce the paper's WMT translation results and not a novel
research contribution. Goal: understand the architecture by building it, verifying it, and running small
controlled experiments on a synthetic task.

**Start here: [RUN_ORDER.md](RUN_ORDER.md)** (quick version: [QUICKSTART.md](QUICKSTART.md)).

## Status (honest)
| Part | Status |
|---|---|
| Core model (`src/transformer_lab/`) | Implemented |
| Unit and reference-equivalence tests | Implemented; 40 pass on CPU in the generation environment |
| Notebook 01 (attention mechanics) | Written and executed once in the generation environment; re-run it yourself and record your own observations |
| Notebook 02 (multi-head attention) | Written and executed once in the generation environment; re-run and record your own observations |
| Notebook 03 (components) | Written and executed once in the generation environment; re-run and record your own observations |
| Notebooks 04-09, data, training, evaluation, experiments, demo, blog | Not yet generated (next batches) |
| Experimental results | None yet. Nothing in this repo reports results that have not been run |

## What is implemented from scratch
Scaled dot-product attention, multi-head attention (with per-head masking hook for ablation), sinusoidal
positional encoding, scaled token embeddings, position-wise FFN, LayerNorm, post-LN encoder/decoder layers,
full encoder-decoder model, padding and causal masks. `torch.nn.Transformer*` and `nn.MultiheadAttention`
are used **only inside tests** as references.

## Deliberate differences from the paper
Separate source/target embeddings with no weight tying; LayerNorm eps = 1e-5; Xavier-uniform init;
no label smoothing or warmup schedule (to be decided when training is added).

## Research questions (planned)
A positional information, B single vs multi-head, C head ablation, D length generalization,
E attention vs causal evidence. Hypotheses will be written before running each experiment.