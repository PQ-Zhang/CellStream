import numpy as np
import matplotlib.pyplot as plt
import torch

import copy

from tqdm import tqdm

class SimData:
    def __init__(self, dim, ngroup, nsamples, t=[0., 1., 2.], v=[], g=[], sigma0=0.1, sigma_main=0.3, sigma_else=0.1, dt=0.01):
        # dim / ngroup / nsamples / sigma0 /sigma_main / sigma_else
        self.dim = dim
        self.ngroup = ngroup
        if dim < ngroup: raise ValueError("`dim` must not be less than `ngroup`")
        self.nsamples = nsamples
        self.sigma0 = sigma0
        self.sigma_main = sigma_main
        self.sigma_else = sigma_else
        # t (ntimes) / v / g
        if len(t)<2 or t[0] != 0.0: 
            raise ValueError("`t` must be a list with at least two elements, starting with 0.0")
        self.t = t
        self.ntimes = len(t)
        v = (v + [1.0] * ngroup)[:ngroup]
        g = (g + [0.0] * ngroup)[:ngroup]
        self.v = v
        self.g = g
        # groups
        groups = [sigma0 * torch.randn(nsamples, dim) for j in range(ngroup)]
        # evolution
        sqrtdt = np.sqrt(dt)
        save_iters = [int(ti/dt) for ti in t]
        iters = save_iters[-1] + 1
        self.data = []
        for iter in tqdm(range(iters)):
            # save
            if iter in save_iters:
                self.data.append(copy.deepcopy(groups))
            # velicity
            for j in range(ngroup):
                groups[j][:, j] += v[j] * dt
            # growth
            for j in range(ngroup):
                mask = torch.zeros(groups[j].shape[0], dtype=torch.bool)
                for i in range(groups[j].shape[0]):
                    if np.random.rand()<dt*abs(g[j]): mask[i] = True
                if g[j]>0:
                    groups[j] = torch.cat([groups[j], groups[j][mask]], dim=0)
                elif g[j]<0:
                    groups[j] = groups[j][~mask]
            # diffusion
            for j in range(ngroup):
                groups[j] += sqrtdt * sigma_else * torch.randn_like(groups[j])
                groups[j][:, j] += sqrtdt * (sigma_main - sigma_else) * torch.randn(groups[j].shape[0])
            
    def slice_t(self, time_index):
        t = self.t[time_index]
        points = torch.cat(self.data[time_index], dim=0)
        group_labels = torch.cat([j * torch.ones(self.data[time_index][j].shape[0]) for j in range(self.ngroup)]).type(torch.int64)
        return t, points, group_labels
    
    def slice_all(self):
        points_list = []
        group_labels_list = []
        for k in range(self.ntimes):
            t, points, group_labels = self.slice_t(k)
            points_list.append(points.clone())
            group_labels_list.append(group_labels.clone())
        labels = torch.cat([self.t[k] * torch.ones(points_list[k].shape[0]) for k in range(self.ntimes)])
        points = torch.cat(points_list, dim=0)
        group_labels = torch.cat(group_labels_list, dim=0)
        return labels, points, group_labels
    
    def real_v_g(self):
        labels, points, group_labels = self.slice_all()
        v = torch.zeros(points.shape[0], self.dim)
        g = torch.zeros(points.shape[0])
        for i in range(points.shape[0]):
            v[i, group_labels[i]] = self.v[group_labels[i]]
            g[i] = self.g[group_labels[i]]
        return v, g

