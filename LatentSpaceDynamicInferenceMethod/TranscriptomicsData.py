import torch
import matplotlib.pyplot as plt

class TranscriptomicsData:
    def __init__(self, name, values, labels, normalize=True, device='cpu'):
        # device / info / labels / values / dim
        self.device = device
        self.name = name
        self.labels = torch.tensor(labels).type(torch.float32).to(device)
        self.values = torch.tensor(values).type(torch.float32).to(device)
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
    
    def abstract(self, show=True):
        print(f'Transcriptomics Data:')
        print(f' | name:    {self.name}')
        print(f' | device:  {self.device}')
        print(f' | dim:     {self.dim}')
        print(f' | n_times: {self.n_times}')
        print(f' | times:   {self.times}')
        print(f' | mass:    {self.mass}')
        print(f' | mass(r): {self.mass_relative}')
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

    def samples(self, n_samples=100, time_index=0):
        if n_samples > self.mass[time_index].item():
            raise ValueError(f'`n_samples` must be less than or equal to mass[{time_index}]!')
        indices = torch.randperm(self.mass[time_index].item())[:n_samples]
        return self.info[self.labels==self.times[time_index].item()][indices]
        