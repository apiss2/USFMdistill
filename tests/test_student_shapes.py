import pytest
import torch

from usfmdistill.models.student import STUDENT_ALIASES, build_student


@pytest.mark.parametrize("alias", sorted(STUDENT_ALIASES))
def test_student_shapes(alias):
    m = build_student(alias, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = m(x)
    assert m.strides == [4, 8, 16, 32]
    assert len(out["stages"]) == 4
    for f, c, s in zip(out["stages"], m.channels, m.strides, strict=False):
        assert f.shape == (2, c, 224 // s, 224 // s)
    assert out["pooled"].shape == (2, m.num_features)
