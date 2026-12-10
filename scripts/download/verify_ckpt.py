import sys

import torch

for p in sys.argv[1:]:
    print("==", p)
    try:
        o = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:
        print("FAILED weights_only=True:", type(e).__name__, str(e)[:500])
        continue
    print("type", type(o).__name__, "nkeys", len(o))
    ks = list(o.keys())
    print("top keys", ks[:10])
    sd = o
    for k in ("state_dict", "model", "module"):
        if isinstance(o, dict) and k in o and isinstance(o[k], dict):
            sd = o[k]
            print("nested under", k, "nkeys", len(sd))
    ks = list(sd.keys())
    print("first keys", ks[:6])
    n = 0
    for k, v in sd.items():
        if any(s in k for s in ("patch_embed", "pos_embed", "rel_pos", "cls_token", "relative_position")) and hasattr(
            v, "shape"
        ):
            print(" ", k, tuple(v.shape))
            n += 1
            if n > 14:
                break
    print("total params", sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
