import torch
import torch.nn as nn

class Autoencoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(Autoencoder, self).__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh()
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()  # let output in [0,1]
        )
    
    def forward(self, x):
        encoded = self.encoded(x)
        decoded = self.decoded(encoded)
        return decoded
    
    def encoded(self, x):
        # M = x[:,0].max()
        # m = x[:,0].min()
        # x[:,0] = (x[:,0]-M)/(M-m) * 0.7 + 0.15
        # x = torch.cat((nn.Sigmoid()(x[:,:1]), x[:,1:]), dim=1)
        return (self.encoder(x)+1)/2
    
    def decoded(self, x):
        x = self.decoder(x)
        x = torch.cat((torch.logit(x[:,:1]), x[:,1:]), dim=1)
        return x

