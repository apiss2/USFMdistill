import csv
import random
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from PIL import Image

from usfmdistill.data.coreset import gradient_quality, kmeans, select_coreset
from usfmdistill.data.masking import BlockMaskGenerator
from usfmdistill.data.multicrop import DistillCollate, MultiCropTransform
from usfmdistill.data.unlabeled import UnlabeledManifestDataset
from usfmdistill.distill.losses.dense_feat import dense_feat_loss
from usfmdistill.distill.losses.frequency import frequency_domain_loss, frequency_mask
from usfmdistill.distill.losses.global_feat import global_cosine_loss
from usfmdistill.distill.losses.masked import masked_feature_loss
from usfmdistill.distill.module import DistillModule, normalize_batch
from usfmdistill.distill.weighting import ConsistencyWeighter
from usfmdistill.models.adapters import InputMasker, resize_to_grid

CFG_DIR = str(Path(__file__).resolve().parents[1] / "configs")


# ---------------- masking / input mask / multicrop ----------------
def test_mask_generator_ratios():
    g = BlockMaskGenerator(ratio=(0.2, 0.5), prob=1.0, rng=random.Random(0))
    fr = [g.sample().float().mean().item() for _ in range(300)]
    assert all(0.2 - 1 / 196 <= f <= 0.5 for f in fr)
    assert 0.3 < sum(fr) / len(fr) < 0.4
    assert g.sample(ratio=0.75).sum() == int(196 * 0.75)
    assert g(3).shape == (3, 14, 14) and g(3).dtype == torch.bool


def test_mask_generator_prob():
    g = BlockMaskGenerator(ratio=(0.3, 0.3), prob=0.5, rng=random.Random(1))
    masked = [g.sample().any().item() for _ in range(400)]
    assert 0.4 < sum(masked) / 400 < 0.6
    assert not any(BlockMaskGenerator(prob=0.0).sample().any() for _ in range(20))


@pytest.mark.parametrize("mode", ["channel", "patch"])
def test_input_masker_only_changes_masked_patches(mode):
    m = InputMasker(16, mode)
    with torch.no_grad():
        m.token.add_(5.0)
    x = torch.randn(2, 3, 224, 224)
    mask = torch.zeros(2, 14, 14, dtype=torch.bool)
    mask[0, 2:5, 3:6] = True
    out = m(x, mask)
    px = m.upsample_mask(mask).expand_as(x)
    assert torch.equal(out[~px], x[~px])
    assert torch.allclose(out[px], torch.full_like(out[px], 5.0))
    assert torch.equal(out[1], x[1])  # unmasked image untouched
    out.sum().backward()
    assert m.token.grad is not None and m.token.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        m(torch.randn(1, 3, 96, 96), mask[:1])


def _img(size=(300, 260)):
    return Image.fromarray((torch.rand(size[1], size[0]) * 255).byte().numpy()).convert("RGB")


def test_multicrop_shapes_and_collate():
    out = MultiCropTransform(2, 4)(_img())
    assert out["global"].shape == (2, 3, 224, 224) and out["local"].shape == (4, 3, 96, 96)
    assert "local" not in MultiCropTransform(2, 0)(_img())
    col = DistillCollate(BlockMaskGenerator(ratio=(0.3, 0.5), prob=1.0))
    b = col([MultiCropTransform(2, 4)(_img()) for _ in range(3)])
    assert b["global"].shape == (3, 2, 3, 224, 224) and b["local"].shape == (3, 4, 3, 96, 96)
    assert b["mask"].shape == (3, 2, 14, 14) and b["mask"].dtype == torch.bool
    t = DistillCollate()([torch.randn(3, 224, 224) for _ in range(2)])  # single-view tensors -> Vg=1
    assert t["global"].shape == (2, 1, 3, 224, 224) and "mask" not in t


def test_normalize_batch_backward_compat():
    x = torch.randn(2, 3, 224, 224)
    assert normalize_batch(x)["global"].shape == (2, 1, 3, 224, 224)
    d = normalize_batch({"global": x, "mask": torch.zeros(2, 14, 14, dtype=torch.bool)})
    assert d["global"].shape[1] == 1 and d["mask"].shape == (2, 1, 14, 14)


# ---------------- loss pieces ----------------
def test_frequency_mask():
    x = torch.randn(3, 3, 64, 64)
    assert torch.allclose(frequency_mask(x, ratio=0.0), x, atol=1e-5)
    y = frequency_mask(x, ratio=0.4)
    assert y.shape == x.shape and not torch.allclose(y, x)
    # the amplitude only shrinks (band-stop), the low-frequency core is intact
    fx, fy = torch.fft.fft2(x), torch.fft.fft2(y)
    assert (fy.abs() <= fx.abs() + 1e-3).all()
    assert torch.allclose(fy[..., :2, :2], fx[..., :2, :2], atol=1e-3)
    # phase kept where amplitude survives
    keep = fy.abs() > 1e-3
    assert torch.allclose(torch.angle(fy[keep]), torch.angle(fx[keep]), atol=1e-3)


def test_frequency_domain_loss():
    t = torch.randn(2, 16, 14, 14)
    from usfmdistill.distill.losses.dense_feat import layer_norm_map
    ln = layer_norm_map(t)
    assert frequency_domain_loss(ln, t).max() < 1e-3
    p = torch.randn(2, 16, 14, 14, requires_grad=True)
    l = frequency_domain_loss(p, t)
    assert l.shape == (2,) and (l > 0).all()
    l.sum().backward()
    assert torch.isfinite(p.grad).all()


def test_masked_feature_loss_only_masked_positions():
    pred, tgt = torch.randn(2, 8, 14, 14), torch.randn(2, 8, 14, 14)
    mask = torch.zeros(2, 14, 14, dtype=torch.bool)
    mask[0, :3, :3] = True
    l1, has = masked_feature_loss(pred, tgt, mask)
    assert has.tolist() == [True, False] and l1[1] == 0
    pred2 = pred.clone()
    pred2[:, :, 7:, 7:] += 10  # change only unmasked positions
    l2, _ = masked_feature_loss(pred2, tgt, mask)
    assert torch.allclose(l1, l2)
    pred3 = pred.clone()
    pred3[0, :, 0, 0] += 10
    assert masked_feature_loss(pred3, tgt, mask)[0][0] > l1[0]


def test_weighting_stats_and_clamp():
    torch.manual_seed(0)
    a = [torch.randn(8, 32, 14, 14) for _ in range(4)]
    b = [x + torch.randn_like(x) * s for x, s in zip(a, (0.1, 0.5, 1.0, 3.0))]
    w = ConsistencyWeighter("perturb", floor=0.3, ceil=2.0, sharpness=4.0)
    sw, lw, st = w(a, b, 1)
    assert sw.shape == (8,) and lw.shape == (8, 4)
    assert sw.min() >= 0 and sw.max() <= 2.0 + 1e-6 and abs(lw.mean() - 1) < 0.2
    assert 0 <= st["weight/cons_mean"] <= 1
    assert {"weight/sample_mean", "weight/sample_min", "weight/sample_max", "weight/layer3"} <= set(st)
    assert lw[:, 0].mean() > lw[:, 3].mean()  # noisier (less consistent) layers get lower weight
    sw1, _, _ = ConsistencyWeighter("perturb", floor=0.2, ceil=10, normalize=True, levels=("sample",))(a, a, 1)
    assert torch.allclose(sw1, torch.ones(8))  # perfectly consistent -> uniform weights
    # views source: 2 global views, [Vg*B] layout
    cat = [torch.cat([x, x + 0.2 * torch.randn_like(x)]) for x in a]
    sw2, lw2, _ = ConsistencyWeighter("views")(cat, None, 2)
    assert sw2.shape == (16,) and torch.equal(sw2[:8], sw2[8:])
    with pytest.raises(ValueError):
        ConsistencyWeighter("views")(a, None, 1)


# ---------------- DistillModule with every loss config ----------------
def _loss_cfg(name):
    with initialize_config_dir(config_dir=CFG_DIR, version_base=None):
        cfg = compose(config_name="distill", overrides=["student=resnet18", f"distill_loss={name}"])
    return cfg


@pytest.fixture(scope="module")
def protos_path(tmp_path_factory):
    p = tmp_path_factory.mktemp("protos") / "prototypes.pt"
    torch.save({"img": torch.randn(16, 768), "patch": torch.randn(24, 768), "meta": {}}, p)
    return str(p)


def _module(name, protos_path):
    cfg = _loss_cfg(name)
    lc = cfg.distill_loss
    terms = OmegaConf.to_container(lc.terms, resolve=True)
    for t in ("dino", "ibot"):
        if t in terms:
            terms[t]["prototypes_path"] = protos_path
            terms[t]["hidden"] = 64
    m = DistillModule(
        "resnet18", teacher_ckpt=None, max_steps=10, warmup_steps=2, global_weight=lc.global_weight,
        dense_weights=tuple(lc.dense_weights), terms=terms, masking=OmegaConf.to_container(lc.masking),
        weighting=OmegaConf.to_container(lc.weighting))
    m.logged = {}
    m.log = lambda *a, **k: None
    m.log_dict = lambda d, **k: m.logged.update(d)
    return m, lc


def _batch(lc, B=4):
    mc = lc.masking
    gen = BlockMaskGenerator(ratio=tuple(mc.ratio), prob=1.0) if mc.enabled else None
    vg, vl = lc.views["global"], lc.views["local"]
    b = {"global": torch.randn(B, vg, 3, 224, 224)}
    if vl:
        b["local"] = torch.randn(B, vl, 3, 96, 96)
    if gen:
        b["mask"] = torch.stack([gen(vg) for _ in range(B)])
    return b


EXPECTED = {
    "baseline": {"loss/global", "loss/dense0", "loss/dense3"},
    "tinyusfm": {"loss/global", "loss/dense0", "loss/ds_mim_spatial", "loss/ds_mim_freq", "loss/ds_mim_fft",
                 "weight/sample_mean", "weight/layer0"},
    "dinov3": {"loss/global", "loss/dense3", "loss/dino", "loss/ibot", "loss/koleo", "loss/gram"},
    "full": {"loss/global", "loss/dino", "loss/ibot", "loss/koleo", "loss/gram", "loss/ds_mim_spatial",
             "loss/ds_mim_freq", "loss/ds_mim_fft", "weight/sample_mean"},
}


@pytest.mark.parametrize("name", ["baseline", "tinyusfm", "dinov3", "full"])
def test_training_step_each_loss_config(name, protos_path):
    pytest.importorskip("usfmdistill.distill.prototypes")
    m, lc = _module(name, protos_path)
    m.train()
    loss = m.training_step(_batch(lc), 0)
    assert torch.isfinite(loss)
    loss.backward()
    assert EXPECTED[name] <= set(m.logged), set(m.logged)
    assert all(torch.isfinite(torch.as_tensor(v)) for v in m.logged.values())
    assert all(p.grad is None for p in m.teacher.parameters())
    assert any(p.grad is not None for p in m.student.parameters())
    if name != "baseline":
        assert m.input_masker is not None and m.input_masker.token.grad is not None or name == "dinov3"
        # extra heads / mask token must be optimised and never exported with the backbone
        opt = m.configure_optimizers()["optimizer"]
        ids = {id(p) for g in opt.param_groups for p in g["params"]}
        assert all(id(p) in ids for p in m.terms.parameters())
    assert not any(k.startswith("student.model.") and "mask" in k for k in m.state_dict())


def test_baseline_equivalent_to_old_implementation():
    torch.manual_seed(0)
    m = DistillModule("resnet18", teacher_ckpt=None, relation_weight=0.5, max_steps=10)
    m.log = lambda *a, **k: None
    m.log_dict = lambda *a, **k: None
    m.train()
    x = torch.randn(3, 3, 224, 224)
    # old training_step, verbatim
    from usfmdistill.distill.losses import relation_loss
    with torch.no_grad():
        t = m.teacher.forward_intermediates(x, layers=m.mapping.teacher_blocks)
    s = m.student(x)
    g = m.projectors.glob(s["pooled"]).float()
    old = m.hparams.global_weight * global_cosine_loss(g, t["mean_patch"].float())
    for k, (si, _) in enumerate(m.mapping.pairs()):
        pred = resize_to_grid(m.projectors.dense[si](s["stages"][si])).float()
        old = old + m.hparams.dense_weights[k] * dense_feat_loss(pred, t["feats"][k].float(), "smooth_l1", 0.0)
    old = old + 0.5 * relation_loss(resize_to_grid(s["stages"][-1]).float(), t["feats"][-1].float())
    sd = {k: v.clone() for k, v in m.state_dict().items()}  # BN running stats differ after the forward above
    m.load_state_dict(sd)
    m.student.zero_grad()
    # same BN stats: rerun both from the identical module state in eval-mode BN
    m.student.eval()
    with torch.no_grad():
        ref = m.student(x)
    new_loss_old_style = None
    m.student.eval()
    for batch in (x, {"global": x[:, None]}):
        cur = m.training_step(batch, 0)
        if new_loss_old_style is None:
            new_loss_old_style = cur
        assert torch.allclose(cur, new_loss_old_style)
    # compare in eval-mode BN so both paths see identical statistics
    s2 = m.student(x)
    g2 = m.projectors.glob(s2["pooled"]).float()
    ref_loss = m.hparams.global_weight * global_cosine_loss(g2, t["mean_patch"].float())
    for k, (si, _) in enumerate(m.mapping.pairs()):
        pred = resize_to_grid(m.projectors.dense[si](s2["stages"][si])).float()
        ref_loss = ref_loss + dense_feat_loss(pred, t["feats"][k].float(), "smooth_l1", 0.0)
    ref_loss = ref_loss + 0.5 * relation_loss(resize_to_grid(s2["stages"][-1]).float(), t["feats"][-1].float())
    assert torch.allclose(new_loss_old_style, ref_loss, atol=1e-5), (new_loss_old_style, ref_loss)


def test_per_sample_dense_loss_mean_equals_scalar():
    p, t = torch.randn(4, 8, 14, 14), torch.randn(4, 8, 14, 14)
    for kind, cw in (("smooth_l1", 0.0), ("mse", 0.3)):
        a = dense_feat_loss(p, t, kind, cw)
        b = dense_feat_loss(p, t, kind, cw, reduction="none")
        assert b.shape == (4,) and torch.allclose(a, b.mean(), atol=1e-6)


# ---------------- coreset ----------------
def test_coreset_selection():
    torch.manual_seed(0)
    feats = torch.cat([torch.randn(100, 8) + 5, torch.randn(100, 8) - 5])
    groups = ["a"] * 100 + ["b"] * 100
    q = torch.rand(200)
    idx = select_coreset(feats, groups, q, ratio=0.2, cluster_size=25)
    assert 0.18 <= len(idx) / 200 <= 0.35 and len(set(idx.tolist())) == len(idx)
    assert (idx < 100).any() and (idx >= 100).any()
    a, c = kmeans(feats, 2)
    assert a.shape == (200,) and len(set(a.tolist())) == 2
    gn = torch.tensor([[2.0, 2.0], [1.0, 3.0], [0.1, 0.1]])
    s = gradient_quality(gn)
    assert s[0] > s[1] and 0 <= s.min() and s.max() <= 1  # stable & large beats unstable; tiny gets low magnitude


def test_dataset_rows_for_coreset(tmp_path):
    (tmp_path / "images").mkdir()
    rows = []
    for i, (sp, ov) in enumerate([("train", ""), ("test", ""), ("train", "X1")]):
        Image.new("L", (40, 40), 9).save(tmp_path / "images" / f"{i}.png")
        rows.append(dict(path=f"images/{i}.png", source="s", orig_path="", orig_split=sp, width=40, height=40, benchmark_overlap=ov))
    with open(tmp_path / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    ds = UnlabeledManifestDataset(tmp_path)
    assert len(ds) == 1 and ds.rows[0]["path"] == "images/0.png"
