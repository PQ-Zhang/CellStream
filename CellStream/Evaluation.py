import torch
import torch.nn.functional as F
import dcor

# ------------------
# consistency without real values
# ------------------

def temperal_consistency(points, labels, radius=0.05):
    dists = torch.cdist(points, points)
    # masks
    neighbors = dists <= radius
    label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    # counts
    same_count = (neighbors & label_mask).sum(dim=1).float()
    total_count = neighbors.sum(dim=1).float()
    # label consistency
    return same_count.sum()/total_count.sum()

def velocity_consistency(points, labels, velocity, radius=0.05):
    # mask
    dists = torch.cdist(points, points)  # (N, N)
    neighbor_mask = (dists <= radius) & (labels.unsqueeze(0) != labels.unsqueeze(1))
    # cosine similarity
    cos_mat = F.cosine_similarity(
        velocity.unsqueeze(1),  # (N, 1, D)
        velocity.unsqueeze(0),  # (1, N, D)
        dim=2
    )  # (N, N)
    cos_mat = cos_mat.masked_fill(~neighbor_mask, float('nan'))
    if cos_mat.numel() == 0: return 1.
    return torch.nanmean(cos_mat).item()  # (N,)

# ------------------
# prediction accuracy with real values
# ------------------

def velocity_accuracy(data, net, autoencoder=None):
    if not data.hasTrueValue:
        raise ValueError("Data does not have true values for velocity and growth rate.")
    if autoencoder: x = autoencoder.encoded(data.info)
    else: x = data.values
    if autoencoder:
        jacobians = []
        for vec in data.info:
            jacobian = torch.autograd.functional.jacobian(autoencoder.encoded, vec)
            jacobians.append(jacobian)
        jacobians = torch.stack(jacobians)
        ones = torch.ones(data.info.shape[0], 1).type(torch.float32)
        real_v = torch.cat((ones, data.real_v), dim=1)
        real_v = (jacobians @ real_v.unsqueeze(-1)).squeeze(-1)
    else: real_v = data.real_v
    vt_real_list = []
    vt_pred_list = []
    for index in range(data.n_times):
        t = data.times[index]
        xt = x[data.labels == t]
        vt_real = real_v[data.labels == t]
        vt_pred = net.v(t, xt)
        vt_real_list.append(vt_real.clone())
        vt_pred_list.append(vt_pred.clone())
    vt_real = torch.cat(vt_real_list, dim=0)
    vt_pred = torch.cat(vt_pred_list, dim=0)
    # dCor
    dcor_value = dcor.distance_correlation(
        vt_real.detach().cpu().numpy(), 
        vt_pred.detach().cpu().numpy()
    )
    return dcor_value
