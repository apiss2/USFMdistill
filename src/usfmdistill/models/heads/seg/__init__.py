from .fpn import FPNHead
from .upernet import UPerNetHead

SEG_DECODERS = {"upernet": UPerNetHead, "fpn": FPNHead}


def build_seg_decoder(kind, in_channels, num_classes, **kw):
    return SEG_DECODERS[kind](list(in_channels), num_classes, **kw)


__all__ = ["FPNHead", "UPerNetHead", "SEG_DECODERS", "build_seg_decoder"]
