import torch.nn.functional as F


def patch_similarity(x):
    t = F.normalize(x.flatten(2).transpose(1, 2), dim=-1)
    return t @ t.transpose(1, 2)


def relation_loss(student_map, teacher_map):
    return F.mse_loss(patch_similarity(student_map), patch_similarity(teacher_map))
