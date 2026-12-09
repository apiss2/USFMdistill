"""DINOv2/v3-style terms (dino, ibot, koleo, gram) built on the fixed USFM prototypes."""
from __future__ import annotations

import torch

from usfmdistill.distill.dino_heads import DINOHead, PatchDINOHead
from usfmdistill.distill.losses.dino import DINOCenter, dino_loss, teacher_targets
from usfmdistill.distill.losses.gram import gram_loss
from usfmdistill.distill.losses.ibot import ibot_loss, ibot_teacher_targets
from usfmdistill.distill.losses.koleo import koleo_loss
from usfmdistill.distill.terms import LossTerm
from usfmdistill.models.adapters import resize_to_grid


class DinoTerm(LossTerm):
    """Image-level DINO: student global (+ local) views vs the teacher's global views over the fixed
    image-level prototypes. Teacher feature = patch mean (the feature the prototypes were built on)."""
    name = "dino"
    needs_local = True  # uses local views when the batch has them

    def __init__(self, weight, protos, in_dim, student_temp=0.1, teacher_temp=0.05, method="center",
                 hidden=2048, n_layers=3, center_momentum=0.9):
        super().__init__(weight)
        self.protos, self.student_temp, self.teacher_temp, self.method = protos, student_temp, teacher_temp, method
        self.head = DINOHead(in_dim, hidden, protos.dim, n_layers)
        self.center = DINOCenter(protos.num_prototypes, center_momentum) if method == "center" else None

    def forward(self, ctx):
        _, lg = self.head(ctx.s["pooled"], self.protos, 1.0)
        s_logits = list(lg.chunk(ctx.Vg))
        if ctx.s_local is not None:
            _, ll = self.head(ctx.s_local["pooled"], self.protos, 1.0)
            s_logits += list(ll.chunk(ll.shape[0] // ctx.B))
        probs = teacher_targets(ctx.t["mean_patch"], self.protos, self.teacher_temp, self.method, self.center)
        pairs = "diag" if ctx.Vg > 1 else None
        return {"dino": (dino_loss(s_logits, list(probs.chunk(ctx.Vg)), self.student_temp, pairs), self.weight)}


class IBotTerm(LossTerm):
    """Patch-level iBOT at masked positions: student stage (resized to 14x14) -> patch head -> patch
    prototypes, against Sinkhorn targets from the teacher's final-normed tokens of the unmasked view."""
    name = "ibot"
    needs_mask = needs_tokens = True

    def __init__(self, weight, protos, in_dim, stage=2, student_temp=0.1, teacher_temp=0.05, method="sinkhorn",
                 hidden=2048, n_layers=3, center_momentum=0.9):
        super().__init__(weight)
        if method not in ("sinkhorn", "center"):
            raise ValueError(method)
        self.protos, self.stage, self.student_temp, self.teacher_temp = protos, stage, student_temp, teacher_temp
        self.method = method
        self.head = PatchDINOHead(in_dim, hidden, protos.dim, n_layers)
        self.center = DINOCenter(protos.num_prototypes, center_momentum) if method == "center" else None

    @torch.no_grad()
    def _targets(self, tokens, mask):
        if self.method == "sinkhorn":
            return ibot_teacher_targets(tokens, self.protos, self.teacher_temp, mask)
        # EMA-centering: softmax((cos - center) / T); the center tracks masked tokens only
        B, D, H, W = tokens.shape
        scores = self.protos.logits(tokens.permute(0, 2, 3, 1).reshape(-1, D), 1.0)
        probs = torch.softmax((scores - self.center.center) / self.teacher_temp, dim=-1)
        if mask.any():
            self.center.update(scores[mask.reshape(-1)])
        return probs.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

    def forward(self, ctx):
        _, logits = self.head(resize_to_grid(ctx.s["stages"][self.stage]), self.protos, 1.0)
        probs = self._targets(ctx.tokens, ctx.mask)
        return {"ibot": (ibot_loss(logits, probs, ctx.mask, self.student_temp), self.weight)}


class KoLeoTerm(LossTerm):
    """KoLeo on the student's global embedding, per global view (uniform spread within the batch)."""
    name = "koleo"

    def forward(self, ctx):
        embs = ctx.global_emb.chunk(ctx.Vg)
        return {"koleo": (sum(koleo_loss(e) for e in embs) / len(embs), self.weight)}


class GramTerm(LossTerm):
    """Gram anchoring: patch-patch similarity of a projected student map matches the teacher's final tokens."""
    name = "gram"
    needs_tokens = True

    def __init__(self, weight, layer=-1):
        super().__init__(weight)
        self.layer = layer

    def forward(self, ctx):
        k = self.layer % len(ctx.mapping.pairs())
        return {"gram": (gram_loss(ctx.dense_pred(k), ctx.tokens), self.weight)}
