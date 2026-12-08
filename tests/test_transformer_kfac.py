import torch
import torch.nn.functional as Fnn

from zgng.kfac_spectral_zeta import KFACSpectralZetaOptimizer
from zgng.transformer_benchmarks import (
    MiniTransformer,
    make_associative_recall_dataset,
    make_transformer_mod_add_dataset,
    train_transformer_single,
)


def test_adam_grafting_preserves_layer_norm_and_updates_embeddings():
    torch.manual_seed(0)
    m1 = MiniTransformer(vocab_size=12, num_classes=4, max_seq_len=6, d_model=16, n_heads=2, d_ff=32, n_layers=1)
    torch.manual_seed(0)
    m2 = MiniTransformer(vocab_size=12, num_classes=4, max_seq_len=6, d_model=16, n_heads=2, d_ff=32, n_layers=1)

    tokens = torch.randint(0, 12, (8, 6))
    targets = torch.randint(0, 4, (8,))

    adam = torch.optim.Adam(m1.parameters(), lr=1e-2)
    with KFACSpectralZetaOptimizer(
        m2, lr=1e-2, s=0.75, adaptive=True, damping=1e-3, ema_decay=0.9, grafting="adam"
    ) as kfac:
        w1_before = {name: p.detach().clone() for name, p in m1.named_parameters()}
        w2_before = {name: p.detach().clone() for name, p in m2.named_parameters()}

        Fnn.cross_entropy(m1(tokens), targets).backward()
        Fnn.cross_entropy(m2(tokens), targets).backward()
        adam.step()
        kfac.step()

        # Non-Linear parameters (Embedding, LayerNorm) must match Adam exactly
        for name in ["tok_emb.weight", "pos_emb.weight", "ln_f.weight", "ln_f.bias"]:
            d1 = dict(m1.named_parameters())[name].detach() - w1_before[name]
            d2 = dict(m2.named_parameters())[name].detach() - w2_before[name]
            assert torch.allclose(d1, d2, atol=1e-6), f"mismatch on {name}"

        # Linear layers must have exact same augmented L2 step norm as Adam, but different direction
        for layer_name in ["blocks.0.attn.q_proj", "blocks.0.fc1", "head"]:
            l1 = dict(m1.named_modules())[layer_name]
            l2 = dict(m2.named_modules())[layer_name]
            dw1 = l1.weight.detach() - w1_before[f"{layer_name}.weight"]
            db1 = l1.bias.detach() - w1_before[f"{layer_name}.bias"]
            dw2 = l2.weight.detach() - w2_before[f"{layer_name}.weight"]
            db2 = l2.bias.detach() - w2_before[f"{layer_name}.bias"]
            norm1 = torch.cat([dw1.reshape(-1), db1.reshape(-1)]).norm()
            norm2 = torch.cat([dw2.reshape(-1), db2.reshape(-1)]).norm()
            assert torch.allclose(norm1, norm2, rtol=1e-4, atol=1e-6)


def test_mini_transformer_datasets_and_grafted_smoke():
    s_ar = make_associative_recall_dataset(n_train=64, n_val=16, n_test=16, seed=0)
    assert s_ar.x_train.shape == (64, 14)
    s_ma = make_transformer_mod_add_dataset(modulus=11, seed=0)
    assert s_ma.x_train.shape[1] == 4
    res = train_transformer_single(
        "kfac_graft_adaptive",
        s_ar,
        epochs=2,
        batch_size=32,
        lr=3e-3,
        weight_decay=1e-2,
        seed=0,
        d_model=16,
        n_heads=2,
        d_ff=32,
        n_layers=1,
    )
    assert 0.0 <= res["test_accuracy"] <= 1.0
    assert 0.35 <= res["kfac_stats"]["kfac_s_mean"] <= 1.0
