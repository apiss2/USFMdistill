import pytest
import torch

from usfmdistill.models.adapters import StagewiseProjectors, map_to_tokens, resize_to_grid, tokens_to_map
from usfmdistill.models.student import build_student


@pytest.mark.parametrize("alias", ["resnet18", "efficientnet_b0"])
def test_projected_stages(alias):
    m = build_student(alias).eval()
    proj = StagewiseProjectors(m.channels).eval()
    with torch.no_grad():
        out = m(torch.randn(2, 3, 224, 224))
        for p, f in zip(proj.dense, out["stages"], strict=False):
            y = resize_to_grid(p(f))
            assert y.shape == (2, 768, 14, 14)
        assert proj.glob(out["pooled"]).shape == (2, 768)


def test_token_roundtrip():
    x = torch.randn(2, 8, 14, 14)
    assert torch.equal(tokens_to_map(map_to_tokens(x)), x)
    assert resize_to_grid(torch.randn(1, 4, 7, 7)).shape == (1, 4, 14, 14)
