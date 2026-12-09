"""Student registry: short aliases -> timm model names. Unknown names pass through to timm."""
from __future__ import annotations

from .base import FeatureBackbone

# DINOv3 ConvNeXt weights are mirrored under the `timm/` org on the HF Hub and were
# downloadable without authentication when checked; if that changes (gated), set
# HF_TOKEN in your environment (never commit it).
STUDENT_ALIASES: dict[str, str] = {
    "resnet18": "resnet18",
    "resnet34": "resnet34",
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
    "convnext_small": "convnext_small",
    "efficientnet_b0": "efficientnet_b0",
    "efficientnet_b3": "efficientnet_b3",
    "regnety_016": "regnety_016",
    "mobilenetv2": "mobilenetv2_100",
    "mobilenetv3_small": "mobilenetv3_small_100",
    "mobilenetv3_large": "mobilenetv3_large_100",
    "mobilenetv4_small": "mobilenetv4_conv_small",
    "mobilenetv4_medium": "mobilenetv4_conv_medium",
    "convnext_tiny_dinov3": "convnext_tiny.dinov3_lvd1689m",
    "convnext_small_dinov3": "convnext_small.dinov3_lvd1689m",
    "convnext_base_dinov3": "convnext_base.dinov3_lvd1689m",
    "convnext_large_dinov3": "convnext_large.dinov3_lvd1689m",
}


def build_student(name: str, pretrained: bool = False, **kwargs) -> FeatureBackbone:
    return FeatureBackbone(STUDENT_ALIASES.get(name, name), pretrained=pretrained, **kwargs)
