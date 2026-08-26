# -*- coding: utf-8 -*-
import torch
import torch.nn.functional as F


def InfoNCE(z1: torch.Tensor, z2: torch.Tensor, adj1 = None, tau=0.2):
    if adj1 != None:
        l1 = _neighborSubspaceContrast(z1, z2, tau, adj1)
        l2 = _neighborSubspaceContrast(z2, z1, tau, adj1)
    else:
        l1 = _infonce(z1, z2, tau)
        l2 = _infonce(z2, z1, tau)
    return (l1 + l2) * 0.5

def _similarity(z1: torch.Tensor, z2: torch.Tensor):
    z1 = F.normalize(z1)
    z2 = F.normalize(z2)
    return torch.mm(z1, z2.t())

def _infonce(z1: torch.Tensor, z2: torch.Tensor, tau):
    f = lambda x: torch.exp(x / tau)
    intra_view_sim = f(_similarity(z1, z1))
    inter_view_sim = f(_similarity(z1, z2))
    pos = inter_view_sim.diag()
    neg = inter_view_sim.sum(dim=1) + intra_view_sim.sum(dim=1) - inter_view_sim.diag() - intra_view_sim.diag()
    loss = -torch.log(pos/(pos + neg))
    return loss.mean() 


def _neighborSubspaceContrast(z1: torch.Tensor, z2: torch.Tensor, tau: float, adj1):
    adj1 = adj1 - torch.diag_embed(adj1.diag())
    #adj2 = adj2 - torch.diag_embed(adj2.diag())
    f = lambda x: torch.exp(x / tau)
    intra_view_sim = f(_similarity(z1, z1))
    inter_view_sim = f(_similarity(z1, z2))
    pos = inter_view_sim.diag() + intra_view_sim.mul(adj1).sum(1) + inter_view_sim.mul(adj1).sum(1)
    # adj1[adj1 > 0] = 1
    adj1 = torch.where(adj1 > 0,
                   torch.ones_like(adj1),
                   torch.zeros_like(adj1))
    
    neg =  intra_view_sim.sum(1) + inter_view_sim.sum(1) \
           - inter_view_sim.diag() - intra_view_sim.diag() \
           - intra_view_sim.mul(adj1).sum(1) - inter_view_sim.mul(adj1).sum(1)#
    loss = pos/(pos + neg) 
    loss = -torch.log(loss)
    return loss.mean()