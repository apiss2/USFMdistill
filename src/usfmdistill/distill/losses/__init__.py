from .dense_feat import dense_feat_loss
from .global_feat import global_cosine_loss
from .relation import patch_similarity, relation_loss

__all__ = ["dense_feat_loss", "global_cosine_loss", "patch_similarity", "relation_loss"]
