import numpy as np
import pytest

from usfmdistill.metrics import SegMetrics, cls_metrics, dice_iou, hd95, macro_f1


def test_cls_metrics_hand():
    probs = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1], [0.1, 0.3, 0.6], [0.6, 0.3, 0.1]])
    target = np.array([0, 1, 2, 1])
    m = cls_metrics(probs, target)
    assert m["acc"] == pytest.approx(0.75)
    # class0: tp1 fp1 fn0 -> 2/3 ; class1: tp1 fp0 fn1 -> 2/3 ; class2: 1.0
    assert m["f1"] == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    # OvR AUC: c0 -> 1.0; c1 pos {.7,.3} vs neg {.1,.3}: (1+1+1+.5)/4 = .875; c2 -> 1.0
    assert m["auc"] == pytest.approx((1.0 + 0.875 + 1.0) / 3)


def test_f1_skips_absent_class():
    assert macro_f1(np.array([0, 0]), np.array([0, 0]), 3) == 1.0


def test_dice_iou():
    p = np.zeros((4, 4), bool); p[:2, :2] = 1          # 4 px
    g = np.zeros((4, 4), bool); g[:2, :3] = 1          # 6 px, overlap 4
    d, i = dice_iou(p, g)
    assert d == pytest.approx(2 * 4 / 10) and i == pytest.approx(4 / 6)
    assert np.isnan(dice_iou(np.zeros((2, 2)), np.zeros((2, 2)))[0])


def test_hd95():
    a = np.zeros((20, 20), bool); a[5:10, 5:10] = 1
    assert hd95(a, a) == 0.0
    b = np.zeros((20, 20), bool); b[5:10, 8:13] = 1   # shifted by 3 px
    assert hd95(a, b) == pytest.approx(3.0, abs=0.01) or 2.5 < hd95(a, b) < 4.5
    assert hd95(a, np.zeros_like(a)) == pytest.approx(np.hypot(20, 20))
    assert np.isnan(hd95(np.zeros_like(a), np.zeros_like(a)))
    # single-pixel masks 5 px apart -> exactly 5
    p = np.zeros((20, 20), bool); p[2, 2] = 1
    q = np.zeros((20, 20), bool); q[2, 7] = 1
    assert hd95(p, q) == pytest.approx(5.0)


def test_seg_metrics_aggregate():
    gt = np.zeros((2, 8, 8), int); gt[0, :4, :4] = 1
    pr = np.zeros((2, 8, 8), int); pr[0, :4, :4] = 1
    m = SegMetrics(2); m.update(pr, gt)   # image 1 both empty -> skipped
    r = m.compute()
    assert r["dice"] == 1.0 and r["iou"] == 1.0 and r["hd95"] == 0.0
    pr[1, 0, 0] = 1                       # false positive on empty GT -> dice 0
    m = SegMetrics(2); m.update(pr, gt)
    assert m.compute()["dice"] == pytest.approx(0.5)
