import torch
import torch.nn as nn

def set_activation_function(activation):
    if activation == 'Tanh':
        return nn.Tanh()
    elif activation == 'relu':
        return nn.ReLU()
    elif activation == 'elu':
        return nn.ELU()
    elif activation == 'leakyrelu':
        return nn.LeakyReLU()

class Net_Velocity(nn.Module):
    def __init__(self, in_out_dim, hidden_dim, n_hiddens, activation='Tanh'):
        super().__init__()
        self.in_out_dim = in_out_dim
        self.hidden_dim = hidden_dim
        self.n_hiddens = n_hiddens
        self.activation = set_activation_function(activation)

        Layers = [in_out_dim+1] + [hidden_dim for i in range(n_hiddens)] + [in_out_dim]
        self.net = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(Layers[i], Layers[i + 1]),
                self.activation,
            ) for i in range(len(Layers) - 2)
            ] + [nn.Linear(Layers[-2], Layers[-1])]
        )

    def forward(self, t, x):
        if not isinstance(t, torch.Tensor): t = torch.tensor(t)
        batchsize = x.shape[0]
        t = t.repeat(batchsize).reshape(batchsize, 1)
        state = torch.cat((t,x),dim=1)
        for layer in self.net:
            state = layer(state)
        return state
    
class Net_Growth(nn.Module):
    def __init__(self, in_out_dim, hidden_dim, activation='Tanh'):
        super().__init__()
        self.in_out_dim = in_out_dim
        self.hidden_dim = hidden_dim
        self.activation = set_activation_function(activation)

        self.net = nn.Sequential(
            nn.Linear(in_out_dim+1, hidden_dim),
            self.activation,
            nn.Linear(hidden_dim,hidden_dim),
            self.activation,
            nn.Linear(hidden_dim,hidden_dim),
            self.activation,
            nn.Linear(hidden_dim,1))
        
    def forward(self, t, x):
        if not isinstance(t, torch.Tensor): t = torch.tensor(t)
        batchsize = x.shape[0]
        t = t.repeat(batchsize).reshape(batchsize, 1)
        state = torch.cat((t,x),dim=1)
        return self.net(state)
    
class Net_UOT(nn.Module):
    def __init__(self, in_out_dim, hidden_dim, n_hiddens, activation='Tanh'):
        super().__init__()
        self.in_out_dim = in_out_dim
        self.hidden_dim = hidden_dim
        self.n_hiddens = n_hiddens
        self.activation = set_activation_function(activation)
        self.v = Net_Velocity(in_out_dim, hidden_dim, n_hiddens, activation)  # v = dx/dt
        self.g = Net_Growth(in_out_dim, hidden_dim, activation)  # g
    
    def forward(self, t, x):
        # v = self.v(t, x).float()
        # g = self.g(t, x).float()
        return self.v(t, x), self.g(t, x)
    
    def inverse(self, T):
        def inverse_forward(t, x):
            return -self.v(T-t, x), -self.g(T-t, x)
        return inverse_forward