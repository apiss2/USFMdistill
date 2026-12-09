from .cls import ClsHead
from .seg import SEG_DECODERS, FPNHead, UPerNetHead, build_seg_decoder

__all__ = ["ClsHead", "FPNHead", "UPerNetHead", "SEG_DECODERS", "build_seg_decoder"]
