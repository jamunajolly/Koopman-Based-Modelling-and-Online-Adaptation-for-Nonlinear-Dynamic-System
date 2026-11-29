import numpy as np
import torch
import torch.nn as nn

def normalize(x, r=1):
    mini = np.min(x, axis=0)
    maxi = np.max(x, axis=0)
    out = 2 * r * (x - mini) / (maxi - mini) - 1
    return out.astype(np.float32)

def R_2(Ysys, Yhat):
    mean = np.mean(Ysys)
    s1 = np.sum((Ysys - Yhat)**2)
    s2 = np.sum((Ysys - mean)**2)
    R_2 = 1 - s1 / s2
    return R_2


class koopmanautoencoder(nn.Module):
    def __init__(self, n, hidden_dim, latent_dim):
        super().__init__()

        self.n = n
        self.hidden = hidden_dim
        self.latent = latent_dim
        self.encoder = nn.Sequential(nn.Linear(n, hidden_dim),nn.Tanh(),nn.Linear(hidden_dim, hidden_dim),nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim))
        self.k = nn.Linear(latent_dim, latent_dim, bias=False)
        self.b = nn.Linear(1, latent_dim, bias=False)
        self.decoder = nn.Linear(latent_dim, n, bias=False)
        self.initialize_weights()

    def initialize_weights(self):

        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.orthogonal_(self.k.weight)
        nn.init.xavier_uniform_(self.b.weight)

    def simulator(self, x_initial, u):
        z = self.encoder(x_initial)
        x_pred = []
        N = u.shape[1]
        for i in range(N):
            ustep = u[:, i, :]
            z_next=self.k(z) + self.b(ustep)
            x_next=self.decoder(z_next)
            x_pred.append(x_next)
            z =self.encoder(x_next)
        x_predicted=torch.stack(x_pred, dim=1)
        return x_predicted
