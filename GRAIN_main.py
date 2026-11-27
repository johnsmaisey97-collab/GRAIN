import pandas as pd
import numpy as np
import random
import os
import sys
import time
import argparse
from sklearn.model_selection import train_test_split

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1,2")
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', "0")

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
import torch.nn as nn
from scGNN import GENELink
from utils import scRNADataset, load_data, adj2saprse_tensor, Evaluation
import GCL.losses as L
import GCL.augmentors as A
# from GCL.models import DualBranchContrast


from augmentor import LearnableAugmentor


from Loss import InfoNCE                         
from SubspaceClustering_ import idr              
from utils_data import geom_mask, random_splits, set_seed, count_nonzero, mean_nonZero, \
        adj_to_edgeIndex_edgeWeight,getMatrix

#=================
from groupcl import GroupReadout, groupwise_js_intra, interspace_divergence_penalty, CLUBEstimator



parser = argparse.ArgumentParser()
parser.add_argument('--lr', type=float, default=3e-3, help='Initial learning rate.')
parser.add_argument('--epochs', type=int, default=20, help='Number of epoch.')
# parser.add_argument('-num_head', type=list, default=[3, 3], help='Number of head attentions.')
parser.add_argument('--alpha', type=float, default=0.2, help='Alpha for the leaky_relu.')


# parser.add_argument('-batch_size', type=int, default=256, help='The size of each batch')
parser.add_argument('--batch_size', '--batch_size', type=int, default=256, help='The size of each batch')
parser.add_argument('--loop', type=bool, default=False, help='whether to add self-loop in adjacent matrix')
parser.add_argument('--seed', type=int, default=8, help='Random seed')
parser.add_argument('--device', type=str, default='cuda:1',
                    help='Torch device, e.g. cuda:0, cuda:1, cuda:2, or cpu')
parser.add_argument('--Type', type=str, default='Hybrid', help='score metric')
parser.add_argument('--flag', type=bool, default=False, help='the identifier whether to conduct causal inference')
# parser.add_argument('-reduction', type=str, default='concate', help='how to integrate multihead attention')
parser.add_argument('--sample', type=str, default='sample1', help='sample')
parser.add_argument('--cell_type', type=str, default='mHSC-GM', help='cell_type')



parser.add_argument('--hidden1_dim', type=int, default=128)
parser.add_argument('--hidden2_dim', type=int, default=64)
parser.add_argument('--hidden3_dim', type=int, default=32)
parser.add_argument('--output_dim',  type=int, default=16)

parser.add_argument('--num_head1', type=int, default=3)
parser.add_argument('--num_head2', type=int, default=3)
parser.add_argument('--reduction', type=str, choices=['concate','mean'], default='concate')
#----------------------------------------


parser.add_argument('--edge_alpha', type=float, default=0.3, help='Hybrid mix weight for dot score')
parser.add_argument('--edge_beta',  type=float, default=0.7, help='Hybrid mix weight for MLP score')
parser.add_argument('--edge_mix_learnable', action='store_true',
                    help='If set, edge_alpha/beta are trainable parameters')
parser.add_argument('--no_edge_mix_softmax', action='store_true',
                    help='Disable softmax normalization of edge_alpha/beta')

parser.add_argument('--edge_mix', type=float, default=0.5,
    help='Hybrid 混合权重（dot 的权重）；beta=1-edge_mix')
#----------------------------------------


parser.add_argument('--aug_mode', type=str, default='gumbel',
                    choices=['gumbel', 'atten'],
                    help='LearnableAugmentor mode')
# parser.add_argument('--aug_keep',   type=float, default=0.8, help='augmentor keep_ratio')
parser.add_argument('--aug_tau',    type=float, default=0.7, help='augmentor gumbel temperature')
parser.add_argument('--aug_heads',  type=int,   default=3,   help='augmentor GAT heads')
parser.add_argument('--aug_hidden', type=int,   default=32,  help='augmentor hidden dim')
#-----------------------------------------------------------------


parser.add_argument('--edge_tau',     type=float, default=0.5, help='edge-level InfoNCE temperature')
parser.add_argument('--score_threshold',  type=float, default=0.2, help='weak negative threshold on scores')
#----------------------------------------------------------------


parser.add_argument('--w_edge_nce', type=float, default=0.3, help='weight for edge-level contrastive loss')
parser.add_argument('--w_node_nce', type=float, default=0.4, help='weight for node/view InfoNCE (jd_con_loss)')


parser.add_argument('--embed_source', type=str, choices=['x2','x1'], default='x2',
                    help='选择使用 encode() 的哪一级表示作为后续对比学习 的输入')


parser.add_argument('--pre_epochs',    type=int,   default=20,   help='pretrain epochs')
parser.add_argument('--pre_lr',        type=float, default=3e-3, help='pretrain LR')
# parser.add_argument('--pre_lr_gamma',  type=float, default=0.99, help='pretrain StepLR gamma')
# parser.add_argument('--lr_gamma',      type=float, default=0.99, help='train StepLR gamma')

parser.add_argument('--tf_count',   type=str, default='500', help='number of TF features, e.g. 1000 or 500')
parser.add_argument('--task_type',   type=str, default='Non-Specific', help='Sepcice')

#-----------------------------------

parser.add_argument('--num_groups',  type=int,   default=4,   help='组数 K')
parser.add_argument('--group_dim',   type=int,   default=64,  help='每组维度 d_g')
parser.add_argument('--g_tau',       type=float, default=0.2, help='组对比温度 τ')
parser.add_argument('--lam_intra',   type=float, default=0.1, help='权重：组内跨视图一致')
parser.add_argument('--lam_inter',   type=float, default=0.1,help='权重：同视图组间解耦')
parser.add_argument('--use_club',    action='store_true',default=False,     help='若指定，则用 CLUB 估计器做组间解耦')
parser.add_argument('--club_hidden', type=int,   default=256, help='CLUB 隐层')
parser.add_argument('--mi_steps',    type=int,   default=1,   help='每步先更新 CLUB 的步数')


#--------------------------------
parser.add_argument('--jd_tau',     type=float, default=0.2)
parser.add_argument('--k',          type=int,   default=3)
parser.add_argument('--lambda_val', type=float, default=1e-2)
parser.add_argument('--gamma',      type=float, default=1e-2)
parser.add_argument('--ratio',      type=float, default=1e-3)
parser.add_argument('--max_iter',   type=int,   default=30)
parser.add_argument('--zs', type=str, default='z')
parser.add_argument('--adaptive_nodes_scope', type=str, choices=['all', 'train_nodes'], default='train_nodes',
                    help='自适应正样本矩阵作用的节点范围；train_nodes 仅使用训练集中出现过的节点')
parser.add_argument('--adaptive_refresh_interval', type=int, default=1,
                    help='每隔多少个 epoch 刷新一次自适应正样本矩阵')
parser.add_argument('--adaptive_start_epoch', type=int, default=1,
                    help='从第几个 epoch 开始启用自适应正样本矩阵（1-based）')
parser.add_argument('--adaptive_loss_interval', type=int, default=1,
                    help='每隔多少个 batch 计算一次节点级对比损失')



#================
parser.add_argument('--test_only', action='store_true',
                    help='只做测试：跳过预训练和训练，直接在 Test 上评测')
parser.add_argument('--ckpt_path', type=str, default='',
                    help='best model 的权重路径；留空则默认使用 model/{cell_type}_best_model.pkl')
parser.add_argument('--ckpt_out', type=str, default='',
                    help='训练时保存 best model 的路径；留空则默认 model/{cell_type}_best_model.pkl')
parser.add_argument('--skip_unlabeled_prediction', action='store_true',
                    help='训练和 test 评估后直接退出，跳过未标注 TF-target 全量预测')
parser.add_argument('--exp_file', type=str, default='',
                    help='Optional expression matrix path. Empty uses the benchmark-derived default.')
parser.add_argument('--tf_file', type=str, default='',
                    help='Optional TF table path. Empty uses the benchmark-derived default.')
parser.add_argument('--train_file', type=str, default='',
                    help='Optional training-label path. Empty uses the benchmark-derived default.')
parser.add_argument('--test_file', type=str, default='',
                    help='Optional test-label path. Empty uses the benchmark-derived default.')
parser.add_argument('--val_file', type=str, default='',
                    help='Optional validation-label path. Empty uses the benchmark-derived default.')

#===================
args = parser.parse_args()
seed = args.seed
random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
np.random.seed(args.seed)
device = torch.device(args.device if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
# if torch.cuda.device_count() > 1:
#     print(f"Using {torch.cuda.device_count()} GPUs!")




if args.edge_mix is not None:
    args.edge_alpha = args.edge_mix
    args.edge_beta  = 1.0 - args.edge_mix

#----------------------------
def getSymmetry(M: torch.Tensor) -> torch.Tensor:
    
    return 0.5 * (M + M.t())

@torch.no_grad()
def get_sampleMatrix(z: torch.Tensor, args):
    
    z = F.normalize(z)
    
    Z, S = idr(z.detach().t(),
                k=args.k, 
               maxIter=args.max_iter,
               gamma=args.gamma, 
               lambda_=args.lambda_val)
    
    # M = Z
    if args.zs == 'z':
        M = Z
    else:
        M = S
    
    # if args.ratio < 1:
    #     k_keep = int(max(1, args.ratio * M.numel()))
    #     thr = torch.topk(M.flatten(), k_keep).values.min()
    #     M = torch.where(M >= thr, M, torch.zeros_like(M))
    
    # M = 0.5 * (M + M.t())
    M = getMatrix(M, args.ratio)
    M = getSymmetry(M)
    
    return M.to(device)

#----------------------------

def _slice_adaptive_nodes(embed1: torch.Tensor, embed2: torch.Tensor, node_ids=None):
    if node_ids is None:
        return embed1, embed2
    return embed1.index_select(0, node_ids), embed2.index_select(0, node_ids)


@torch.no_grad()
def refresh_adaptive_matrix(model, data_feature, adj, args, node_ids=None):
    
    was_training = model.training
    model.eval()

    index = adj.coalesce().indices()
    size = adj.coalesce().size()

    x1, edge_index1, edge_weight1 = aug1(data_feature, index)
    x2, edge_index2, edge_weight2 = aug2(data_feature, index)

    edge_index1 = edge_index1.to(device)
    edge_index2 = edge_index2.to(device)

    v1 = torch.ones((edge_index1.shape[1]), device=device)
    v2 = edge_weight2.to(device).flatten()
    adj1 = torch.sparse_coo_tensor(edge_index1, v1, size).coalesce()
    adj2 = torch.sparse_coo_tensor(edge_index2, v2, size).coalesce()

    dummy_pairs = torch.zeros((1, 2), dtype=torch.long, device=device)
    embed1, _, _, _ = model.encoder(data_feature, adj1, dummy_pairs)
    embed2, _, _, _ = model.encoder(data_feature, adj2, dummy_pairs)
    embed1, embed2 = _slice_adaptive_nodes(embed1.detach(), embed2.detach(), node_ids)

    M1 = get_sampleMatrix(embed1, args)
    M2 = get_sampleMatrix(embed2, args)
    matrix = (M1 + M2).detach()

    if was_training:
        model.train()

    return matrix

#--------
def build_edge_embed(tf_emb, tgt_emb, pairs, mode='concat'):
    """
    tf_emb, tgt_emb : [N, d]   # full_graph node embeddings
    pairs           : LongTensor [B, 2] (TF idx, Gene idx)
    return          : [B, 2d]  (concat)  or  [B, d] (hadamard)
    """
    tf_vec  = tf_emb[pairs[:, 0]]
    tgt_vec = tgt_emb[pairs[:, 1]]
    if mode == 'hadamard':
        return tf_vec * tgt_vec
    return torch.cat([tf_vec, tgt_vec], dim=1)


def edge_infoNCE(pos_e1, pos_e2, neg_e1, neg_e2, temperature=0.5):
    
    
    # sim_pos = F.cosine_similarity(pos_e1, pos_e2, dim=1) / temperature   # [P]
    
    # sim_neg = torch.mm(pos_e1 / pos_e1.norm(dim=1, keepdim=True),
    #                    (neg_e2 / neg_e2.norm(dim=1, keepdim=True)).T) / temperature  # [P,Q]

    # numerator   = torch.exp(sim_pos)
    # denominator = numerator + torch.exp(sim_neg).sum(dim=1)
    # loss = -torch.log(numerator / denominator + 1e-8).mean()
    # return loss
    
    sim_pos_1 = F.cosine_similarity(pos_e1, pos_e2, dim=1) / temperature
    sim_neg_1 = torch.mm(
        F.normalize(pos_e1),              # [P,d]
        F.normalize(neg_e2).T) / temperature   # [P,Q]

    
    sim_pos_2 = sim_pos_1                
    sim_neg_2 = torch.mm(
        F.normalize(pos_e2),
        F.normalize(neg_e1).T) / temperature

    loss_1 = -torch.log(
        torch.exp(sim_pos_1) /
        (torch.exp(sim_pos_1) + torch.exp(sim_neg_1).sum(1) + 1e-8)
    ).mean()

    loss_2 = -torch.log(
        torch.exp(sim_pos_2) /
        (torch.exp(sim_pos_2) + torch.exp(sim_neg_2).sum(1) + 1e-8)
    ).mean()

    return 0.5 * (loss_1 + loss_2)
#---------

class GRAIN(nn.Module):
    def __init__(self, encoder):
        super(GRAIN, self).__init__()
        self.encoder = encoder  

    
    def forward(self, data_feature, adj, train_data):
        index = adj.coalesce().indices()  
        v = adj.coalesce().values()       
        size = adj.coalesce().size()      

        
        
        x1, edge_index1, edge_weight1 = aug1(data_feature, index)
        x2, edge_index2, edge_weight2 = aug2(data_feature, index)

        #---------------------------
        edge_index1 = edge_index1.to(device)
        edge_index2 = edge_index2.to(device)
         #---------------------------

        v1 = torch.ones((edge_index1.shape[1])).to(device)
        # v2 = torch.ones((edge_index2.shape[1])).to(device)
        
        
        v2 = edge_weight2.to(device).flatten()
        adj1 = torch.sparse_coo_tensor(edge_index1, v1, size)
        adj2 = torch.sparse_coo_tensor(edge_index2, v2, size)

   
        embed1, tf_embed1, target_embed1, pred1 = self.encoder(data_feature, adj1, train_data)
        embed2, tf_embed2, target_embed2, pred2 = self.encoder(data_feature, adj2, train_data)

        return embed1, tf_embed1, target_embed1, pred1, embed2, tf_embed2, target_embed2, pred2



def gnn_train(data_feature, adj1, adj2, gnn_model, optimizer, scheduler):

    pretrain_loss = 0.0
    for train_x, train_y in DataLoader(train_load, batch_size=args.batch_size, shuffle=True):
        gnn_model.train()
        optimizer.zero_grad()

        if args.flag:
            train_y = train_y.to(device)
        else:
            train_y = train_y.to(device).view(-1, 1)
        
        z1, train_tf1, train_target1, pred1 = gnn_model(data_feature, adj1, train_x)
        z2, train_tf2, train_target2, pred2 = gnn_model(data_feature, adj2, train_x)
       
       
        if args.flag:
            pred1 = torch.softmax(pred1, dim=1) 
            pred2 = torch.softmax(pred2, dim=1)
        else:
            pred1 = torch.sigmoid(pred1)
            pred2 = torch.sigmoid(pred2)

        #--------------
        
        # loss1 = bce_fn(logits1, train_y.float())
        # loss2 = bce_fn(logits2, train_y.float())
        #---------------

        
        loss1 = F.binary_cross_entropy(pred1, train_y)
        loss2 = F.binary_cross_entropy(pred2, train_y)

        loss = loss1 + loss2
        
        loss.backward(retain_graph=True)
        # loss.backward()
        optimizer.step()
        scheduler.step()

        pretrain_loss += loss.item()

    return float(pretrain_loss), pred1, pred2



def pretrain(data_feature, adj, model, epochs=20):
    
    optimizer = torch.optim.Adam(list(model.parameters()) + list(aug2.parameters()), lr=args.pre_lr)   
    scheduler = StepLR(optimizer, step_size=1, gamma=0.99)

    index = adj.coalesce().indices()   
    v = adj.coalesce().values()        
    size = adj.coalesce().size()       

    for epoch in range(1, epochs + 1):

        x1, edge_index1, edge_weight1 = aug1(data_feature, index)
        x2, edge_index2, edge_weight2 = aug2(data_feature, index)

        v1 = torch.ones((edge_index1.shape[1])).to(device)
        # v2 = torch.ones((edge_index2.shape[1])).to(device)

        
        #v1 = edge_weight1.to(device)        # 
        v2 = edge_weight2.to(device).flatten()
        adj1 = torch.sparse_coo_tensor(edge_index1, v1, size)  
        adj2 = torch.sparse_coo_tensor(edge_index2, v2, size)  

        pre_train_loss, pred1, pred2 = gnn_train(data_feature, adj1, adj2, model, optimizer, scheduler)
        
        # print('Epoch:{}'.format(epoch), 'pre-train loss:{:.5F}'.format(pre_train_loss))


def train(model, optimizer, scheduler, epoch, adaptive_state, score_threshold=args.score_threshold, tau=args.edge_tau):

    #current_weight = min(0.3, epoch / args.epochs * 0.3)
    #node_weight = min(0.4, epoch / args.epochs * 0.4)s
    #edge_weight = min(0.5, epoch / args.epochs * 0.5)
    running_loss = 0.0
    adaptive_enabled = args.w_node_nce > 0 and (epoch + 1) >= args.adaptive_start_epoch
    adaptive_node_ids = train_node_ids if args.adaptive_nodes_scope == 'train_nodes' else None

    if adaptive_enabled:
        needs_refresh = (
            adaptive_state['matrix'] is None or
            adaptive_state['epoch'] is None or
            (epoch + 1 - args.adaptive_start_epoch) % max(args.adaptive_refresh_interval, 1) == 0
        )
        if needs_refresh:
            adaptive_state['matrix'] = refresh_adaptive_matrix(
                model=model,
                data_feature=data_feature,
                adj=adj,
                args=args,
                node_ids=adaptive_node_ids,
            )
            adaptive_state['epoch'] = epoch + 1
            adaptive_state['node_ids'] = adaptive_node_ids
            matrix_nodes = adaptive_state['matrix'].size(0)
            print(f"[INFO] epoch={epoch+1} refreshed adaptive matrix on {matrix_nodes} nodes")

    for batch_idx, (train_x, train_y) in enumerate(DataLoader(train_load, batch_size=args.batch_size, shuffle=True), start=1):
        train_x = train_x.to(device)
        model.train()
        optimizer.zero_grad()

        if args.flag:
            train_y = train_y.to(device)
        else:
            train_y = train_y.to(device).view(-1, 1)
        
        embed1, tf1, tgt1, pred1, embed2, tf2, tgt2, pred2 = model(data_feature, adj, train_x)
        
        
        
        

        #======================
        if args.lam_intra > 0 or args.lam_inter > 0:
            
            G_u = group_readout(embed1)   
            G_r = group_readout(embed2)   

            
            loss_g_intra = groupwise_js_intra(G_u, G_r, tau=args.g_tau)  

            
            if not args.use_club:
                loss_g_inter = interspace_divergence_penalty(G_u, tau=args.g_tau) + interspace_divergence_penalty(G_r, tau=args.g_tau)
            else:
                
                for _ in range(args.mi_steps):
                    mi_optim.zero_grad()
                    mi_loss = club_u.nll(G_u, G_u[torch.randperm(G_u.size(0))]) + club_r.nll(G_r, G_r[torch.randperm(G_r.size(0))])
                    mi_loss.backward()
                    mi_optim.step()
                
                loss_g_inter = club_u.upper_bound(G_u, G_u) + club_r.upper_bound(G_r, G_r)
        else:
            loss_g_intra = embed1.new_tensor(0.0)
            loss_g_inter = embed1.new_tensor(0.0)

        #==================================

        #------
        
        
        # Matrix2 = get_sampleMatrix(z2, args, args.max_iter)
        # Matrix = Matrix1 + Matrix2
        loss_node_ids = adaptive_state.get('node_ids')
        if loss_node_ids is None:
            loss_node_ids = adaptive_node_ids

        selected_embed1, selected_embed2 = _slice_adaptive_nodes(
            embed1, embed2, loss_node_ids)

        if adaptive_enabled and adaptive_state.get('matrix') is not None and batch_idx % max(args.adaptive_loss_interval, 1) == 0:
            jd_con_loss = InfoNCE(selected_embed1, selected_embed2, adaptive_state['matrix'], tau=args.jd_tau)
        elif args.w_node_nce > 0:
            jd_con_loss = InfoNCE(selected_embed1, selected_embed2, None, tau=args.jd_tau)
        else:
            jd_con_loss = embed1.new_tensor(0.0)
        

        #--------
        if args.w_edge_nce > 0:
            
            pos_mask = (train_y.squeeze() == 1)
            neg_mask = (train_y.squeeze() == 0)
            pos_idx  = train_x[pos_mask]     # [P,2]
            neg_idx  = train_x[neg_mask]     # [Q,2]

            
            weak_neg = torch.empty((0, 2), dtype=torch.long, device=device) 
            with torch.no_grad():
                tf_vec  = tf1[train_x[:,0]]        # [B,d]
                tgt_all = tgt1                     # [N,d]
                score_matrix = torch.sigmoid(tf_vec @ tgt_all.T)  # [B,N]
                mask_known   = torch.ones_like(score_matrix, dtype=torch.bool)
                for tf,g in pos_set: mask_known[:,g] = False
                for tf,g in neg_set: mask_known[:,g] = False
                weak_mask = (score_matrix < score_threshold) & mask_known
                new_pairs = torch.nonzero(weak_mask)   # (row_idx, gene_idx)
                if new_pairs.numel() > 0:
                    weak_neg  = torch.stack([train_x[new_pairs[:,0],0], new_pairs[:,1]], dim=1).to(device)
            if weak_neg.shape[0] > 0:
                neg_idx  = torch.cat([neg_idx, weak_neg], dim=0)

            
            pos_e1 = build_edge_embed(tf1, tgt1, pos_idx)  # view1
            pos_e2 = build_edge_embed(tf2, tgt2, pos_idx)  # view2
            neg_e1 = build_edge_embed(tf1, tgt1, neg_idx)
            neg_e2 = build_edge_embed(tf2, tgt2, neg_idx)

            # ===  InfoNCE ===
            loss_con = edge_infoNCE(pos_e1, pos_e2, neg_e1, neg_e2, temperature=args.edge_tau)
        else:
            loss_con = embed1.new_tensor(0.0)
        #--------
        if args.flag:
            pred1 = torch.softmax(pred1, dim=1)
            pred2 = torch.softmax(pred2, dim=1)
        else:
            pred1 = torch.sigmoid(pred1)
            pred2 = torch.sigmoid(pred2)

        #------------------
        # logits1, logits2 = pred1, pred2
        # loss_BCE1 = bce_fn(logits1, train_y.float())
        # loss_BCE2 = bce_fn(logits2, train_y.float())
        #--------------------

        
        loss_BCE1 = F.binary_cross_entropy(pred1, train_y)
        loss_BCE2 = F.binary_cross_entropy(pred2, train_y)

        

        loss = loss_BCE1 + loss_BCE2 + args.w_edge_nce * loss_con + args.w_node_nce * jd_con_loss + args.lam_intra * loss_g_intra + args.lam_inter * loss_g_inter  
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += loss.item()
        
    return running_loss
# Load Data
# exp_file = 'Benchmark Datasets/' + 'Non-Specific Dataset/' + args.cell_type + '/TFs+500/BL--ExpressionData.csv'
# tf_file = 'Benchmark Datasets/' + 'Non-Specific Dataset/' + args.cell_type + '/TFs+500/TF.csv'


# test_file = 'Data/Non-Specific/' + args.cell_type + ' 500/' + args.sample + '/Test_set.csv'
# val_file = 'Data/Non-Specific/' + args.cell_type + ' 500/' + args.sample + '/Validation_set.csv'
exp_file   = 'Benchmark Datasets/' + args.task_type +' Dataset/' + args.cell_type + '/TFs+' + args.tf_count + '/BL--ExpressionData.csv'
tf_file    = 'Benchmark Datasets/' + args.task_type +' Dataset/' + args.cell_type + '/TFs+' + args.tf_count + '/TF.csv'

train_file = 'Data/'+ args.task_type + '/' + args.cell_type + ' ' +args.tf_count + '/' + args.sample + '/Train_set.csv'
test_file  = 'Data/'+ args.task_type + '/' + args.cell_type + ' ' +args.tf_count + '/' + args.sample + '/Test_set.csv'
val_file   = 'Data/'+ args.task_type + '/' + args.cell_type + ' ' +args.tf_count + '/' + args.sample + '/Validation_set.csv'

exp_file = args.exp_file or exp_file
tf_file = args.tf_file or tf_file
train_file = args.train_file or train_file
test_file = args.test_file or test_file
val_file = args.val_file or val_file

#----------
print(f"[INFO] Loading labels from: {train_file}")
label_df = pd.read_csv(train_file,usecols=['TF', 'Target', 'Label'])
print(label_df.columns)
print(f"[INFO] label_df 总行数: {len(label_df)}")
print(label_df.shape)  




pos_set = set(map(tuple, label_df[label_df.Label == 1][['TF', 'Target']].values)) 
neg_set = set(map(tuple, label_df[label_df.Label == 0][['TF', 'Target']].values))
all_tfs   = sorted(label_df['TF'].unique().tolist())
# for i, item in enumerate(pos_set):
#     print(item)   #(930, 922)
#     if i >= 9:

print(f"[INFO] 正样本边总数: {len(pos_set)}") 
# for i, item in enumerate(neg_set):
#     print(item)
#     if i >= 9:
#         break
print(f"[INFO] 负样本边总数: {len(neg_set)}")
print("[INFO] TF 节点编号 (all_tfs) 示例：", all_tfs[:10])
print(f"[INFO] TF 节点总数: {len(all_tfs)}")
train_node_ids = torch.tensor(
    sorted(set(label_df['TF'].tolist()).union(set(label_df['Target'].tolist()))),
    dtype=torch.long,
    device=device,
)
print(f"[INFO] 自适应节点范围（train_nodes）大小: {train_node_ids.numel()}")
#----------

# Normalization
data_input = pd.read_csv(exp_file, index_col=0)
loader = load_data(data_input)
feature = loader.exp_data()    

print('feature shape ', feature.shape)

tf = pd.read_csv(tf_file, index_col=0)['index'].values.astype(np.int64)

feature = torch.from_numpy(feature)  
tf = torch.from_numpy(tf)  

data_feature = feature.to(device)
tf = tf.to(device)


train_data = pd.read_csv(train_file, index_col=0).values#
test_data = pd.read_csv(test_file, index_col=0).values
validation_data = pd.read_csv(val_file, index_col=0).values


train_load = scRNADataset(train_data, feature.shape[0], flag=args.flag)
#
adj = train_load.Adj_Generate(tf, loop=args.loop) 

adj = adj2saprse_tensor(adj)


train_data = torch.from_numpy(train_data) #
#print(train_data)   TFindex，targetindex，label    17, 1081,    1
test_data = torch.from_numpy(test_data)
val_data = torch.from_numpy(validation_data)

#----------------------------------

num_pos = int((train_data[:, -1] == 1).sum())
num_neg = int((train_data[:, -1] == 0).sum())
pos_weight = torch.tensor(num_neg / num_pos, dtype=torch.float32, device=device)

if pos_weight < 1:
    pos_weight = torch.tensor(1.0 / pos_weight, device=device)   

bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

# num_pos = int((train_data[:, -1] == 1).sum())
# num_neg = int((train_data[:, -1] == 0).sum())
# pos_weight = torch.tensor(num_neg / num_pos, dtype=torch.float32, device=device)
print(f"[INFO] #Pos={num_pos}, #Neg={num_neg}, pos_weight={pos_weight:.2f}")
#----------------------------------


# Construct Model
# contrast_model = DualBranchContrast(loss=L.InfoNCE(tau=0.2), mode='L2L', intraview_negs=False).to(device)
encoder = GENELink(input_dim=feature.size()[1],  
                 hidden1_dim=args.hidden1_dim,   
                 hidden2_dim=args.hidden2_dim,  
                 hidden3_dim=args.hidden3_dim,  
                 output_dim=args.output_dim,      
                 num_head1=args.num_head1,      
                 num_head2=args.num_head2,      
                 alpha=args.alpha,                
                 device=device,                   
                 type=args.Type,
                 reduction=args.reduction,          

                  
                edge_alpha_init=args.edge_alpha,
                edge_beta_init=args.edge_beta,
                edge_mix_learnable=args.edge_mix_learnable,
                edge_mix_softmax=(not args.no_edge_mix_softmax),  
                embed_source=args.embed_source,
                 ).to(device)                                    


adj = adj.to(device)  
train_data = train_data.to(device)  
test_data = test_data.to(device)
validation_data = val_data.to(device)

model_path = 'model'
if not os.path.exists(model_path):
    os.makedirs(model_path)

# Data Augmentation



aug1 = A.Identity()
aug2 = LearnableAugmentor(
        in_dim=feature.size(1),
        hidden_dim=args.aug_hidden,
        heads=args.aug_heads,
        mode=args.aug_mode,
        keep_ratio=0.8,
        tau=args.aug_tau
).to(device)

# Pretrain encoder
pre_epochs = args.pre_epochs
if pre_epochs > 0:
    pretrain(data_feature, adj, encoder, pre_epochs)

model = GRAIN(encoder=encoder)   
model = model.to(device)


# if args.test_only:

#     model_path = 'model'
#     if not os.path.exists(model_path):
#         os.makedirs(model_path)
#     ckpt = args.ckpt_path if args.ckpt_path else os.path.join(model_path, f"{args.cell_type}_best_model.pkl")
#     if not os.path.isfile(ckpt):



#     sd = torch.load(ckpt, map_location=device)
#     model.load_state_dict(sd)
#     model.eval()


#     with torch.no_grad():
#         _, _, _, _, _, _, _, score = model(data_feature, adj, test_data)
#         if args.flag:
#             score = torch.softmax(score, dim=1)
#         else:
#             score = torch.sigmoid(score)

#         AUC, AUPR, AUPR_norm = Evaluation(
#             y_pred=score, y_true=test_data[:, -1], flag=args.flag)

#     print(f"[TEST-ONLY] ckpt={ckpt}")
#     print('test_AUC:{:.3F}'.format(AUC), 'test_AUPR:{:.3F}'.format(AUPR))
#     sys.exit(0)


#=========================================
with torch.no_grad():
    
    tmp_embed, _, _, _ = encoder(data_feature, adj, train_data[:2].to(device))
in_dim = tmp_embed.size(1)


group_readout = GroupReadout(
    d_in = in_dim,    
    d_g  = args.group_dim,
    K    = args.num_groups
).to(device)


#====================================================

if args.use_club:
    club_u = CLUBEstimator(d=args.group_dim, hidden=args.club_hidden).to(device)
    club_r = CLUBEstimator(d=args.group_dim, hidden=args.club_hidden).to(device)
    mi_optim = torch.optim.Adam(list(club_u.parameters()) + list(club_r.parameters()), lr=args.lr)
#===================================================

# optimizer = Adam(list(model.parameters()) + list(aug2.parameters()), lr=args.lr)
optimizer = Adam(list(model.parameters()) + list(aug2.parameters()) + list(group_readout.parameters()), lr=args.lr)
#optimizer = Adam(model.parameters(), lr=3e-3)

scheduler = StepLR(optimizer, step_size=1, gamma=0.99)  




# Train model
AUC_Threshold = 0  
best_val_auc = 0.0   
best_ckpt_path = args.ckpt_out if args.ckpt_out else os.path.join(model_path, f"{args.cell_type}_best_model.pkl")
best_ckpt_dir = os.path.dirname(best_ckpt_path)
if best_ckpt_dir:
    os.makedirs(best_ckpt_dir, exist_ok=True)
adaptive_state = {'matrix': None, 'epoch': None, 'node_ids': None}

for epoch in range(args.epochs):
    model.train()
   
    running_loss = train(model, optimizer, scheduler, epoch, adaptive_state)
    
    model.eval()
    _, _, _, _, _, _, _, score = model(data_feature, adj, validation_data)
    
    
    
    if args.flag:
        score = torch.softmax(score, dim=1)
    else:
        score = torch.sigmoid(score)
        
    AUC, AUPR, AUPR_norm = Evaluation(
        y_pred=score, y_true=validation_data[:, -1], flag=args.flag)
    
    # print('Epoch:{}'.format(epoch + 1),
    #       'train loss:{:.5F}'.format(running_loss),
    #       'AUC:{:.3F}'.format(AUC),
    #       'AUPR:{:.3F}'.format(AUPR))
    
    # if AUC > best_AUC:
    #     best_AUC = AUC
    #     patience_counter = 0
    #     torch.save(model.state_dict(), model_path + '/' + args.cell_type + '_best_model.pkl')
    # else:
    #     patience_counter += 1
    #     print(f"[INFO] EarlyStop count: {patience_counter}/{early_stop_patience}")
    #     if patience_counter >= early_stop_patience:
    #         print(f"[INFO] Early stopping at epoch {epoch+1}")
    #         break

    
    print(f"[VAL] epoch={epoch+1} AUC:{AUC:.6f} AUPR:{AUPR:.6f}")

    if AUC > best_val_auc:
        best_val_auc  = AUC
        torch.save(model.state_dict(), best_ckpt_path)


print(f"VAL_AUC_BEST:{best_val_auc:.6f}")

# Load best model and test
model.load_state_dict(torch.load(best_ckpt_path))
model.eval()

_, _, _, _, _, _, _, score = model(data_feature, adj, test_data)

if args.flag:
    score = torch.softmax(score, dim=1)
else:
    score = torch.sigmoid(score)




# import pandas as pd

# pairs  = test_data[:, :2].cpu().numpy()    
# scores = score.cpu().numpy().reshape(-1)


# df_edges = pd.DataFrame(pairs, columns=['TF','Target'])
# df_edges['Score'] = scores
# df_edges = df_edges.sort_values('Score', ascending=False)


# df_edges.to_csv('pred_edges.csv', index=False)


# df_edges.head(1500).to_csv('pred_top1500_edges.csv', index=False)




AUC, AUPR, AUPR_norm = Evaluation(
    y_pred=score, y_true=test_data[:, -1], flag=args.flag)
# print(score)
print('test_AUC:{:.3F}'.format(AUC), 'test_AUPR:{:.3F}'.format(AUPR))
print(f"[INFO] best checkpoint: {best_ckpt_path}")

if args.skip_unlabeled_prediction:
    print("[INFO] skip_unlabeled_prediction set; exiting before unlabeled edge prediction.")
    sys.exit(0)



#===================================================================================================================================
def eval_and_dump(split_name, edge_tensor, out_prefix='pred'):
    model.eval()
    with torch.no_grad():
        _, _, _, _, _, _, _, s = model(data_feature, adj, edge_tensor)
        s = torch.softmax(s, dim=1)[:, 1] if args.flag else torch.sigmoid(s).view(-1)

    
    AUC, AUPR, AUPR_norm = Evaluation(y_pred=s, y_true=edge_tensor[:, -1], flag=args.flag)
    print(f'{split_name}_AUC:{AUC:.3f} {split_name}_AUPR:{AUPR:.3f}')

    
    tf_idx = edge_tensor[:, 0].detach().cpu().numpy().astype(int)
    tg_idx = edge_tensor[:, 1].detach().cpu().numpy().astype(int)
    lbl    = edge_tensor[:, -1].detach().cpu().numpy().astype(int)
    sc_np  = s.detach().cpu().numpy()

    import pandas as pd
    gene_names = data_input.index.to_numpy()   
    df = pd.DataFrame({
        'TF_index': tf_idx,
        'TF_gene':  gene_names[tf_idx],
        'Target_index': tg_idx,
        'Target_gene':  gene_names[tg_idx],
        'Score': sc_np,
        'Label': lbl,
    })
    df.to_csv(f'{out_prefix}_{split_name}_all.csv', index=False)
#=======================================================================================================================================

# eval_and_dump('train', train_data)
# eval_and_dump('val',   validation_data)
# eval_and_dump('test',  test_data)
# === end ===



# ---------- Predict unlabeled TF–Target edges and keep TOP-3000 ----------

import numpy as np
import pandas as pd
import torch


lbl_tr  = pd.read_csv(train_file, usecols=['TF','Target','Label'])
lbl_va  = pd.read_csv(val_file,   usecols=['TF','Target','Label'])
lbl_te  = pd.read_csv(test_file,  usecols=['TF','Target','Label'])
all_lbl = pd.concat([lbl_tr[['TF','Target']],
                     lbl_va[['TF','Target']],
                     lbl_te[['TF','Target']]], axis=0, ignore_index=True)
labeled_pairs = set(map(tuple, all_lbl.values))


exclude = {}
for tf_idx, g_idx in labeled_pairs:
    exclude.setdefault(int(tf_idx), set()).add(int(g_idx))


N_genes    = feature.shape[0]                       
gene_names = data_input.index.tolist()              
tf_df      = pd.read_csv(tf_file)                   
tf_idx_all = tf_df['index'].astype(int).values     
tf_map     = dict(zip(tf_df['index'], tf_df.get('TF', tf_df['index']).values))

print(len(tf_df))


model.eval()
chunk = 200_000    
pred_blocks = []

with torch.no_grad():
    for t in tf_idx_all:
        ban = exclude.get(int(t), set())
        
        if len(ban) == 0:
            cand_genes = np.arange(N_genes, dtype=np.int64)
        else:
            cand_genes = np.setdiff1d(np.arange(N_genes, dtype=np.int64),
                                      np.fromiter(ban, dtype=np.int64, count=len(ban)),
                                      assume_unique=False)
        if cand_genes.size == 0:
            continue

        tf_col = np.full(cand_genes.shape[0], int(t), dtype=np.int64)
        pairs  = np.column_stack([tf_col, cand_genes])  # [M,2]

        
        for i in range(0, pairs.shape[0], chunk):
            batch_pairs = torch.from_numpy(pairs[i:i+chunk]).long().to(device)
            
            *_ , pred_logits = model(data_feature, adj, batch_pairs)
            
            if args.flag:
                probs = torch.softmax(pred_logits, dim=1)[:, 1]
            else:
                probs = torch.sigmoid(pred_logits).view(-1)
            block = np.column_stack([batch_pairs[:,0].cpu().numpy(),
                                     batch_pairs[:,1].cpu().numpy(),
                                     probs.cpu().numpy()])
            pred_blocks.append(block)





# if len(pred_blocks) == 0:

# else:
#     all_pred = np.vstack(pred_blocks)                         # [K,3] -> (TF_idx, Target_idx, Score)
#     df_pred  = pd.DataFrame(all_pred, columns=['TF','Target','Score'])
#     df_pred['TF']     = df_pred['TF'].astype(int)
#     df_pred['Target'] = df_pred['Target'].astype(int)
#     df_pred.sort_values('Score', ascending=False, inplace=True)

#     keep_n = min(TOPK, len(df_pred))
#     topk = df_pred.head(keep_n).copy()

#     topk['TF_name']     = topk['TF'].map(lambda x: tf_map.get(x, str(x)))
#     topk['Target_name'] = topk['Target'].map(lambda x: gene_names[x] if 0 <= x < len(gene_names) else str(x))

#     cols = ['TF','TF_name','Target','Target_name','Score']
#     out_path = 'pred_unlabeled_top200000_311.csv'
#     topk[cols].to_csv(out_path, index=False, float_format='%.6f')



TOPK_PER_TF = 400
SCORE_MIN   = 0.6

if len(pred_blocks) == 0:
    print("[WARN] 没有找到可预测的未标注边。")
else:
    all_pred = np.vstack(pred_blocks)                         # [K,3] -> (TF_idx, Target_idx, Score)
    df_pred  = pd.DataFrame(all_pred, columns=['TF','Target','Score'])
    df_pred['TF']     = df_pred['TF'].astype(int)
    df_pred['Target'] = df_pred['Target'].astype(int)

    df_pred['Score']  = pd.to_numeric(df_pred['Score'], errors='coerce')

    n_before = len(df_pred)
    
    df_pred = df_pred[df_pred['Score'] >= SCORE_MIN].copy()
    n_after = len(df_pred)
    print(f"[INFO] 分数阈值过滤 >= {SCORE_MIN}: {n_before} -> {n_after}")

    
    df_top = (df_pred
              .sort_values(['TF', 'Score'], ascending=[True, False])
              .groupby('TF', sort=False)
              .head(TOPK_PER_TF)
              .reset_index(drop=True))

    
    df_top['TF_name']     = df_top['TF'].map(lambda x: tf_map.get(x, str(x)))
    df_top['Target_name'] = df_top['Target'].map(lambda x: gene_names[x] if 0 <= x < len(gene_names) else str(x))

    cols = ['TF','TF_name','Target','Target_name','Score']
    out_path = f'pred_unlabeled_top{TOPK_PER_TF}_perTF_0.6_.csv'
    df_top[cols].to_csv(out_path, index=False, float_format='%.6f')

    n_tfs = df_top['TF'].nunique()
    print(f"[DONE] 每个 TF 取前 {TOPK_PER_TF} 条，共 {len(df_top)} 条；涵盖 {n_tfs} 个 TF。已保存 -> {out_path}")
#==========================================================================================================================
