from .dense_feat import dense_feat_loss, layer_norm_map
from .dino import DINOCenter, dino_loss, sinkhorn_knopp, teacher_targets
from .frequency import frequency_domain_loss, frequency_mask
from .global_feat import global_cosine_loss
from .gram import gram_loss
from .ibot import ibot_loss, ibot_teacher_targets
from .koleo import koleo_loss
from .masked import masked_feature_loss
from .relation import patch_similarity, relation_loss

__all__ = [
    "DINOCenter",
    "dense_feat_loss",
    "dino_loss",
    "frequency_domain_loss",
    "frequency_mask",
    "global_cosine_loss",
    "gram_loss",
    "ibot_loss",
    "ibot_teacher_targets",
    "koleo_loss",
    "layer_norm_map",
    "masked_feature_loss",
    "patch_similarity",
    "relation_loss",
    "sinkhorn_knopp",
    "teacher_targets",
]
