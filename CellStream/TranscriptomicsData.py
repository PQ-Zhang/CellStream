import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

class TranscriptomicsData:
    def __init__(self, name, values, labels, normalize=True, device='cpu', real_v=None, real_g=None):
        # device / info / labels / values / dim
        self.device = device
        self.name = name
        if isinstance(labels, torch.Tensor): self.labels = labels.type(torch.float32).to(device)
        else: self.labels = torch.tensor(labels).type(torch.float32).to(device)
        if isinstance(values, torch.Tensor): self.values = values.type(torch.float32).to(device)
        else: self.values = torch.tensor(values).type(torch.float32).to(device)
        if normalize:
            M = self.values.max(0)[0]
            m = self.values.min(0)[0]
            M[torch.eq(M, m)] += 1
            m[torch.eq(M, m)] -= 1
            self.values = 0.05 + 0.9 * (self.values - m) / (M - m)
        else:
            if (self.values.min()<0) or (self.values.max()>1):
                print('\n   Warning: The values contains elements that are >1 or <0!\n')
        self.info = torch.cat((self.labels.unsqueeze(-1), self.values), dim=1)
        self.dim = self.values.shape[-1]
        # times / mass / n_times / mass_relative
        self.times, self.mass = torch.unique(self.labels, return_counts=True)
        self.n_times = self.times.shape[0]
        self.mass_relative = (self.mass / self.mass[0]).type(torch.float32)
        # true value: hasTrueValue / real_v / real_g
        # if normalize is True, real_v and real_g must be modify !!! but now it incomplete
        self.hasTrueValue = (real_v is not None) and (real_g is not None)
        if self.hasTrueValue:
            if not isinstance(real_v, torch.Tensor): real_v = torch.tensor(real_v)
            if not isinstance(real_g, torch.Tensor): real_g = torch.tensor(real_g)
            if (real_v.shape[0] != values.shape[0]) or (real_v.shape[1] != self.dim) or (real_g.shape[0] != values.shape[0]):
                raise ValueError("`real_v` must be a tensor with shape [n_samples, dim] and `real_g` must be a tensor with shape [n_samples]")
            if normalize: real_v = 0.9 * real_v / (M - m)
            self.real_v = real_v.type(torch.float32).to(device)
            self.real_g = real_g.type(torch.float32).to(device)
    
    def abstract(self, show=True):
        print(f'Transcriptomics Data:')
        print(f' | name:         {self.name}')
        print(f' | device:       {self.device}')
        print(f' | dim:          {self.dim}')
        print(f' | n_times:      {self.n_times}')
        print(f' | times:        {self.times}')
        print(f' | mass:         {self.mass}')
        print(f' | mass(r):      {self.mass_relative}')
        print(f' | hasTrueValue: {self.hasTrueValue}')
        if show: self.show()
    
    def show(self, dim1=0, dim2=1, s=1, alpha=1, figsize=(5,5)):
        plt.figure(figsize=figsize)
        plt.scatter(self.values[:,dim1].cpu().detach().numpy(), 
                    self.values[:,dim2].cpu().detach().numpy(), 
                    c=self.labels.cpu().detach().numpy(), 
                    s=s, alpha=alpha, 
                    )
        plt.xlim([0,1])
        plt.ylim([0,1])
    
    def save_csv(self, filename):
        if not filename.endswith('.csv'):
            raise ValueError("Filename must end with '.csv'")
        columns = ['time'] + [f'x{i+1}' for i in range(self.dim)]
        df = pd.DataFrame(self.info.cpu().detach().numpy(), columns=columns)
        df.to_csv(filename, index=False)

    def samples(self, n_samples=100, time_index=0):
        if n_samples > self.mass[time_index].item():
            raise ValueError(f'`n_samples` must be less than or equal to mass[{time_index}]!')
        indices = torch.randperm(self.mass[time_index].item())[:n_samples]
        return self.info[self.labels==self.times[time_index].item()][indices]
        