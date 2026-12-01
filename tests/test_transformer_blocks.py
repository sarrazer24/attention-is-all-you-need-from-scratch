import torch
from transformer_lab.transformer import Transformer
from transformer_lab.transformer_blocks import EncoderLayer, DecoderLayer


def make(**kw):
    return Transformer(src_vocab=12, tgt_vocab=12, d_model=16, n_heads=2, n_layers=2, d_ff=32, **kw).eval()


def test_layer_shapes():
    x = torch.randn(2, 6, 16)
    y, w = EncoderLayer(16, 2, 32)(x)
    assert y.shape == x.shape and w.shape == (2, 2, 6, 6)
    z, ws, wc = DecoderLayer(16, 2, 32)(torch.randn(2, 4, 16), x)
    assert z.shape == (2, 4, 16) and wc.shape == (2, 2, 4, 6)


def test_model_output_shape_and_variable_lengths():
    m = make()
    for s, t in [(3, 3), (7, 5), (1, 1)]:
        assert m(torch.randint(1, 12, (2, s)), torch.randint(1, 12, (2, t))).shape == (2, t, 12)


def test_decoder_is_causal():
    m = make(); src = torch.randint(1, 12, (1, 5)); tgt = torch.randint(1, 12, (1, 6))
    a = m(src, tgt); tgt2 = tgt.clone(); tgt2[0, -1] = (tgt2[0, -1] % 11) + 1
    b = m(src, tgt2)
    assert torch.allclose(a[:, :-1], b[:, :-1], atol=1e-6)


def test_padding_in_source_does_not_change_nonpad_outputs():
    m = make(); tgt = torch.randint(1, 12, (1, 4))
    src = torch.tensor([[3, 4, 5]]); src_pad = torch.tensor([[3, 4, 5, 0, 0]])
    assert torch.allclose(m(src, tgt), m(src_pad, tgt), atol=1e-5)


def test_dropout_off_in_eval_is_deterministic():
    m = Transformer(12, 12, 16, 2, 2, 32, dropout=0.5).eval()
    s, t = torch.randint(1, 12, (2, 4)), torch.randint(1, 12, (2, 4))
    assert torch.equal(m(s, t), m(s, t))


def test_no_positional_encoding_flag_changes_output_not_shape():
    torch.manual_seed(0); a = make(); torch.manual_seed(0); b = make(use_positional_encoding=False)
    s, t = torch.randint(1, 12, (1, 4)), torch.randint(1, 12, (1, 4))
    assert a(s, t).shape == b(s, t).shape and not torch.allclose(a(s, t), b(s, t))


def test_pad_embedding_rows_are_zero_after_init():
    m = make()
    assert m.src_emb.tok.weight[0].abs().sum() == 0 and m.tgt_emb.tok.weight[0].abs().sum() == 0