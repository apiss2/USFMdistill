import torch.nn.functional as F


def global_cosine_loss(student_global, teacher_pooled):
    """1 - cosine(proj(student pooled), teacher pooled), mean over batch."""
    return (1 - F.cosine_similarity(student_global, teacher_pooled, dim=-1)).mean()
