# groupcl.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_add_pool

class GroupReadout(nn.Module):
    
    def __init__(self, d_in: int, d_g: int, K: int):    
        super().__init__()
        self.Wk = nn.Linear(d_in, d_g, bias=False)       
        self.Wv = nn.Linear(d_in, d_g, bias=False)
        self.Q  = nn.Parameter(torch.randn(d_g, K) * 0.02)  
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.Wk.weight)
        nn.init.xavier_uniform_(self.Wv.weight)

    @torch.cuda.amp.autocast(enabled=False)
    def forward(self, U: torch.Tensor):
        
        Kmat = self.Wk(U)     # [N, d_g]
        Vmat = self.Wv(U)     # [N, d_g]
        A = torch.softmax(Kmat @ self.Q, dim=0)  
        G = Vmat.T @ A                            # [d_g, K]
        G = G.T                                   # [K, d_g]
        G = F.normalize(G, dim=1)                 
        return G  



def groupwise_js_intra(G_u: torch.Tensor, G_r: torch.Tensor, tau: float = 0.2):  
    
    Gu = F.normalize(G_u, dim=1)
    Gr = F.normalize(G_r, dim=1)
    S  = (Gu @ Gr.T) / max(tau, 1e-6)  # [K,K]

    pos = torch.diagonal(S)                        # [K]
    neg = S[~torch.eye(S.size(0), dtype=torch.bool, device=S.device)]  # [K*(K-1)]

    loss = F.softplus(-pos).mean() + F.softplus(neg).mean()  
    return loss



def interspace_divergence_penalty(G: torch.Tensor, tau: float = 0.2):   
    
    G = F.normalize(G, dim=1)                                      
    S = (G @ G.T) / max(tau, 1e-6)  
    off = S[~torch.eye(S.size(0), dtype=torch.bool, device=S.device)]    
    return F.softplus(off).mean()                                  



class CLUBEstimator(nn.Module):
    
    def __init__(self, d: int, hidden: int = 2_56):
        super().__init__()
        self.mu = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, d))
        self.lv = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, d))

    def forward(self, x):
        mu, logvar = self.mu(x), self.lv(x).clamp_(-5, 5)
        return mu, logvar

    def upper_bound(self, x, y):
        mu, logvar = self(x)
        inv = torch.exp(-logvar)
        pos = -0.5 * ((y - mu) ** 2 * inv).sum(dim=1)           # E_joint
        y_shuf = y[torch.randperm(y.size(0))]
        neg = -0.5 * ((y_shuf - mu) ** 2 * inv).sum(dim=1)      # E_prod
        return (pos - neg).mean() * (-1.0)   

    def nll(self, x, y):
        mu, logvar = self(x)
        inv = torch.exp(-logvar)
        return 0.5 * (((y - mu) ** 2) * inv + logvar).sum(dim=1).mean()
