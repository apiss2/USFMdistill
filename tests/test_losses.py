import torch

from usfmdistill.distill.losses import dense_feat_loss, global_cosine_loss, patch_similarity, relation_loss


def test_global():
    a = torch.randn(4, 768)
    assert global_cosine_loss(a, a).abs() < 1e-5
    assert abs(global_cosine_loss(a, -a) - 2) < 1e-5


def test_dense():
    t = torch.randn(2, 16, 14, 14) * 5 + 3
    tn = torch.nn.functional.layer_norm(t.permute(0, 2, 3, 1), (16,)).permute(0, 3, 1, 2)
    for kind in ("smooth_l1", "mse"):
        assert dense_feat_loss(tn, t, kind) < 1e-5
    p = torch.randn(2, 16, 14, 14, requires_grad=True)
    l = dense_feat_loss(p, t, cosine_weight=0.5)
    l.backward()
    assert l > 0 and p.grad is not None


def test_relation():
    x = torch.randn(2, 8, 14, 14)
    assert patch_similarity(x).shape == (2, 196, 196)
    assert relation_loss(x, x) < 1e-8
    assert relation_loss(x, torch.randn_like(x)) > 0
