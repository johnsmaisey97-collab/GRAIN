# ! /usr/bin/env python
# -*- coding: utf-8 -*-
# vim:fenc=utf-8
# Utility functions for graph datasets and reproducible splits.

import torch_geometric.transforms as T
import warnings
warnings.filterwarnings('ignore')
import torch
import numpy as np
import random
from torch_geometric.datasets import Planetoid
from torch_geometric.datasets import Amazon
from torch_geometric.datasets import WikipediaNetwork
from torch_geometric.datasets import Actor
from torch_geometric.datasets import WebKB
from torch_geometric.datasets import Coauthor
from torch_geometric.datasets import WikiCS
import os
from torch_geometric.utils import dense_to_sparse
def DataLoader(name):
    name = name.lower()
    root_path = os.environ.get(
        'TORCH_GEOMETRIC_ROOT',
        os.path.join(os.path.expanduser('~'), '.cache', 'torch_geometric'),
    )
    if name in ['cora', 'citeseer', 'pubmed']:
        dataset = Planetoid(root_path, name, split='random', num_train_per_class=20, num_val=500, num_test=1000,
                            transform=T.NormalizeFeatures())

    elif name in ['computers', 'photo']:
        dataset = Amazon(root_path, name, T.NormalizeFeatures())

    elif name in ['cs', 'physics']:
        dataset = Coauthor(root_path, name, T.NormalizeFeatures())

    elif name in ['chameleon', 'squirrel']:
        # use everything from "geom_gcn_preprocess=False" and
        # only the node label y from "geom_gcn_preprocess=True"
        preProcDs = WikipediaNetwork(
            root=root_path, name=name, geom_gcn_preprocess=True, transform=T.NormalizeFeatures())
        dataset = WikipediaNetwork(
            root=root_path, name=name, geom_gcn_preprocess=True, transform=T.NormalizeFeatures())
        data = dataset[0]
        data.edge_index = preProcDs[0].edge_index
        dataset.data = data
        return dataset

    elif name in ['film']:
        dataset = Actor(root=root_path+'/Actor', transform=T.NormalizeFeatures())
        dataset.name=name
    elif name in ['texas', 'cornell', 'wisconsin']:
        dataset = WebKB(root=root_path, name=name, transform=T.NormalizeFeatures())
    elif name in ['wikics']:
        dataset = WikiCS(root=root_path+'/WikiCS', transform=T.NormalizeFeatures())
    else:
        raise ValueError(f'dataset {name} not supported in dataloader')
    return dataset

def index_to_mask(index, size):
    mask = torch.zeros(size, dtype=torch.bool, device=index.device)
    mask[index] = 1
    return mask

def random_splits(data, num_classes, num_train, num_val, Flag=0):
    indices = []
    for i in range(num_classes):
        index = (data.y == i).nonzero().view(-1)
        index = index[torch.randperm(index.size(0))]
        indices.append(index)

    train_index = torch.cat([i[:num_train] for i in indices], dim=0)
    if Flag == 0:
        rest_index = torch.cat([i[num_train:] for i in indices], dim=0)
        rest_index = rest_index[torch.randperm(rest_index.size(0))]

        data.train_mask = index_to_mask(train_index, size=data.num_nodes)
        data.val_mask = index_to_mask(rest_index[:num_val], size=data.num_nodes)
        data.test_mask = index_to_mask(
            rest_index[num_val:], size=data.num_nodes)
    else:
        val_index = torch.cat([i[num_train:num_train + num_val]
                               for i in indices], dim=0)
        rest_index = torch.cat([i[num_train+num_val:] for i in indices], dim=0)
        rest_index = rest_index[torch.randperm(rest_index.size(0))]
        data.train_mask = index_to_mask(train_index, size=data.num_nodes)
        data.val_mask = index_to_mask(val_index, size=data.num_nodes)
        data.test_mask = index_to_mask(rest_index, size=data.num_nodes)
    return data

def count_nonzero(tensor):
    nonzero_indices = torch.nonzero(tensor)
    nonzero_count = nonzero_indices.size(0)
    return nonzero_count

def mean_nonZero(tensor):
    non_zero_elements = torch.masked_select(tensor, tensor != 0)
    mean_non_zero = torch.mean(non_zero_elements.float())  
    return mean_non_zero.item()  

def getMatrix(matrix, pr):
    non_zero_values = matrix[matrix != 0]
    if non_zero_values.numel() == 0:
        return matrix

    num_ones = max(1, int(pr * non_zero_values.numel()))
    num_ones = min(num_ones, non_zero_values.numel())

    
    threshold_value = torch.topk(non_zero_values, k=num_ones, largest=True).values.min()
    matrix[matrix < threshold_value] = 0.0
    return matrix

def ratio_of_values(tensor, threshold= 0.5):
    greater_than_threshold = tensor > threshold
    count_gt_threshold = greater_than_threshold.sum().item()
    non_zero_count = (tensor != 0).sum().item()
    if non_zero_count > 0:
        ratio = count_gt_threshold / non_zero_count
    else:
        ratio = 0.0
    return ratio

def scale(z):
    zmax = z.max(dim=1, keepdim=True)[0]
    zmin = z.min(dim=1, keepdim=True)[0]
    z_std = (z - zmin) / (zmax - zmin)
    z_scaled = z_std
    return z_scaled

def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

def geom_mask(dataset_name, data, split_id=0):
    name = dataset_name
    split_path = os.environ.get(
        'GRAIN_SPLIT_PATH',
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'splits'),
    )
    file_path = os.path.join(split_path, f'{name}_split_0.6_0.2_{split_id}.npz')
    splits_lst = np.load(file_path, allow_pickle=True)
    mask = {'train_mask':[], 'val_mask':[], 'test_mask':[]}
    for key in splits_lst:
        if not torch.is_tensor(splits_lst[key]):
            mask[key] = torch.as_tensor(splits_lst[key])
    train_mask = mask['train_mask']
    val_mask = mask['val_mask']
    test_mask = mask['test_mask']
    data.train_mask = train_mask.bool()
    data.val_mask = val_mask.bool()
    data.test_mask = test_mask.bool()
    return data

def adj_to_edgeIndex_edgeWeight(adj):
    edge_index, edge_weight = dense_to_sparse(adj)
    return edge_index, edge_weight

def adj_to_edgeIndex(adj):
    edge_index = adj.nonzero().t().contiguous()
    return edge_index#.long()

def show_results(Results): #appended
    test_acc_mean = np.mean(Results, axis=0) * 100
    test_acc_std = np.sqrt(np.var(Results, axis=0)) * 100
    #confidence_interval = 1.96 * test_acc_std/np.sqrt(10)
    #print(f'Model on dataset {args.dataset}, in 10 repeated experiment:')
    #print(f'Test acc mean= {test_acc_mean:.2f} ± {confidence_interval:.2f} \t val acc mean = {val_acc_mean:.2f}')
    return test_acc_mean, test_acc_std
