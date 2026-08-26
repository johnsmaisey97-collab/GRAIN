# # augmentor.py
# import torch
# import torch.nn as nn
# import torch.nn.functional as F





# augmentor_pyg.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class LearnableAugmentor(nn.Module):
    def __init__(self, in_dim, 
    hidden_dim=32,
    heads=3,
    mode="gumbel",
    keep_ratio=0.8,           
    tau=0.5):                
        super().__init__()
        self.gat = GATConv(
            in_channels=in_dim,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,         
            dropout=0.1,
            edge_dim=None,
            add_self_loops=False  
        )
        self.mode = mode
        assert self.mode in {"gumbel", "atten"}, \
            f"mode must be 'gumbel' or 'atten', got {self.mode}"
        self.keep_ratio = keep_ratio
        self.tau = tau

    def forward(self, x, edge_index):
        
        _, attn_weights = self.gat(x, edge_index, return_attention_weights=True)
        
        
        if isinstance(attn_weights, tuple):
            _, attn = attn_weights
        else:
            attn = attn_weights.values

        attn = attn.mean(dim=1)  

        attn = torch.sigmoid(attn) 
        

        
        if self.mode == "topk":
            
            k = int(attn.numel() * self.keep_ratio)
            topk_mask = torch.zeros_like(attn, dtype=torch.bool)
            topk_idx  = torch.topk(attn, k=k, largest=True)[1]
            topk_mask[topk_idx] = True

            edge_index = edge_index[:, topk_mask]   
            attn       = attn[topk_mask]            

        elif self.mode == "gumbel":
            
            
            g = -torch.empty_like(attn).exponential_().log()   # Gumbel(0,1)
            logits = torch.log(attn + 1e-9)                    # logit(α)
            y = torch.sigmoid((logits + g) / self.tau)         # σ((logit+g)/τ)
            attn = y                                           
           
        elif self.mode == "atten":
            pass  
        
        ###########################################

        return x, edge_index, attn.to(x.device)
        
        # if attn.dim() > 1:
        #     attn = attn.squeeze(-1)
        # return x, edge_index, attn.to(x.device)

# class LearnableAugmentor(nn.Module):
#     """








#     """
#     def __init__(self, g_sp, in_dim, hidden_dim=32, heads=3, keep_ratio=0.8):
#         super().__init__()
#         self.keep_ratio = keep_ratio
        


#         g_coo   = g_sp.coalesce()
#         #src, dst = g_coo.indices()
#         src, dst = g_coo.indices()[0], g_coo.indices()[1]
#         num_n   = g_sp.size(0)
#         self.g  = dgl.graph((src, dst), num_nodes=num_n)


#         self.gat = GAT(
#             g=self.g,
#             num_layers=1,
#             in_dim=in_dim,
#             num_hidden=hidden_dim,

#             activation=F.elu,
#             feat_drop=0.0,
#             attn_drop=0.0,
#             negative_slope=0.2
#         )


#     def forward(self, x, edge_index_src):
#         """


#         """
#         print("[DEBUG] self.g.device:", self.g.device)


#         x_cpu = x.cpu()

#         attn  = self.gat.g.edata['a']   # shape [E, heads]
#         attn  = attn.mean(1).to(x.device)           # → [E]


#         # E     = attn.size(0)
#         # k     = int(E * self.keep_ratio)
#         # topk  = torch.topk(attn, k=k, largest=True).indices
#         # edge_index = self.g.edges(order='eid')
#         # src, dst   = edge_index[0][topk], edge_index[1][topk]


#         # new_eidx  = torch.stack([src, dst], dim=0)
#         # new_ewei  = torch.ones_like(src, dtype=x.dtype)
#         # return x, new_eidx, new_ewei
#         src, dst = edge_index_src[0], edge_index_src[1]


#         return x, new_eidx, new_ewei
