import torch
import torch.nn.functional as F


def label_consistency(points, labels, radius=0.1):
    dists = torch.cdist(points, points)
    # masks
    neighbors = dists <= radius
    label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    # counts
    same_count = (neighbors & label_mask).sum(dim=1).float()
    total_count = neighbors.sum(dim=1).float()
    # ratios
    ratios = torch.where(
        total_count > 0,
        same_count / total_count,
        -torch.ones_like(total_count)  # 无邻居时设为-1
    )
    # return same_count, total_count, ratios
    return same_count.sum()/total_count.sum()

def velocity_consistency(points, labels, velocity, radius=0.1):
    # 计算距离矩阵和邻居掩码
    dists = torch.cdist(points, points)  # (N, N)
    neighbor_mask = (dists <= radius) & (labels.unsqueeze(0) != labels.unsqueeze(1))
    # 计算余弦相似度矩阵
    cos_mat = F.cosine_similarity(
        velocity.unsqueeze(1),  # (N, 1, D)
        velocity.unsqueeze(0),  # (1, N, D)
        dim=2
    )  # (N, N)
    # 掩码处理（排除自身和对角线）
    cos_mat = cos_mat.masked_fill(~neighbor_mask, float('nan'))
    # 计算每个点的均值（忽略NaN）
    # return torch.nanmean(cos_mat, dim=1)  # (N,)
    return torch.nanmean(cos_mat)  # (N,)