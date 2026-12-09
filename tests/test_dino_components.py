import torch

from usfmdistill.distill.dino_heads import DINOHead, PatchDINOHead
from usfmdistill.distill.losses.dino import DINOCenter, dino_loss, sinkhorn_knopp, teacher_targets
from usfmdistill.distill.losses.gram import gram_loss
from usfmdistill.distill.losses.ibot import ibot_loss, ibot_teacher_targets
from usfmdistill.distill.losses.koleo import koleo_loss
from usfmdistill.distill.prototypes import FixedPrototypes

D, K = 32, 16


def protos():
    torch.manual_seed(0)
    return FixedPrototypes(torch.randn(K, D))


def test_prototype_logits_shapes():
    p = protos()
    assert p.logits(torch.randn(5, D), 0.1).shape == (5, K)
    assert p.logits(torch.randn(2, 7, D)).shape == (2, 7, K)
    assert p.logits(torch.randn(2, D, 3, 3)).shape == (2, K, 3, 3)
    assert torch.allclose(p.prototypes.norm(dim=-1), torch.ones(K), atol=1e-5)


def test_heads():
    p = protos()
    emb, lg = DINOHead(20, 64, D)(torch.randn(4, 20), p)
    assert emb.shape == (4, D) and lg.shape == (4, K)
    assert torch.allclose(emb.norm(dim=-1), torch.ones(4), atol=1e-5)
    emb, lg = PatchDINOHead(20, 64, D)(torch.randn(2, 20, 5, 5), p)
    assert emb.shape == (2, D, 5, 5) and lg.shape == (2, K, 5, 5)


def test_sinkhorn():
    torch.manual_seed(0)
    s = torch.randn(256, K)
    q = sinkhorn_knopp(s, 0.5, 5)
    assert torch.allclose(q.sum(1), torch.ones(256), atol=1e-4)
    marg = q.mean(0)
    assert torch.allclose(marg, torch.full((K,), 1 / K), atol=0.01)


def test_teacher_targets_center():
    p = protos()
    c = DINOCenter(K)
    t = teacher_targets(torch.randn(8, D), p, 0.1, "center", c)
    assert torch.allclose(t.sum(1), torch.ones(8), atol=1e-5)
    assert c.center.abs().sum() > 0


def test_dino_loss_min_at_match():
    p = protos()
    torch.manual_seed(1)
    f = torch.randn(8, D)
    t = [teacher_targets(f, p, 0.05, "sinkhorn"), teacher_targets(f + 0.01, p, 0.05, "sinkhorn")]
    s_match = [torch.log(t[0] + 1e-9) * 0.1, torch.log(t[1] + 1e-9) * 0.1, p.logits(torch.randn(8, D))]
    s_rand = [p.logits(torch.randn(8, D)) for _ in range(3)]
    l_match = dino_loss(s_match, t, 0.1)
    l_rand = dino_loss(s_rand, t, 0.1)
    assert l_match.ndim == 0 and l_match < l_rand
    # student view 0 vs teacher 1, student 1 vs teacher 0, student 2 vs both: 4 pairs
    assert dino_loss(s_rand, t, 0.1, same_view_pairs=None).ndim == 0


def test_ibot_ignores_unmasked():
    torch.manual_seed(0)
    s = torch.randn(2, K, 4, 4)
    t = torch.softmax(torch.randn(2, K, 4, 4), 1)
    mask = torch.zeros(2, 4, 4, dtype=torch.bool)
    mask[:, :2] = True
    l1 = ibot_loss(s, t, mask)
    s2 = s.clone()
    s2[:, :, 2:] += torch.randn(2, K, 2, 4) * 5
    assert torch.allclose(l1, ibot_loss(s2, t, mask))
    assert ibot_loss(s, t, torch.zeros_like(mask)) == 0
    p = protos()
    tgt = ibot_teacher_targets(torch.randn(2, D, 4, 4), p, 0.1, mask)
    assert tgt.shape == (2, K, 4, 4)
    assert torch.allclose(tgt.sum(1)[mask], torch.ones(int(mask.sum())), atol=1e-4)
    assert tgt.sum(1)[~mask].abs().max() == 0


def test_koleo():
    torch.manual_seed(0)
    clustered = torch.randn(1, 16) + 0.05 * torch.randn(32, 16)
    spread = torch.randn(32, 16)
    assert koleo_loss(spread) < koleo_loss(clustered)
    assert koleo_loss(spread).ndim == 0


def test_gram():
    x = torch.randn(2, 8, 5, 5)
    assert gram_loss(x, x) < 1e-10
    assert gram_loss(x, torch.randn(2, 8, 5, 5)) > 0
    assert gram_loss(torch.randn(2, 8, 3, 3), x).ndim == 0
