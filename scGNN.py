import torch
import torch.nn as nn
import torch.nn.functional as F


class GENELink(nn.Module):
    def __init__(self, input_dim, hidden1_dim, hidden2_dim, hidden3_dim, output_dim, num_head1, num_head2,
                 alpha, device, type, reduction,
                 edge_alpha_init: float = 0.5,
                 edge_beta_init: float = 0.5,
                 edge_mix_learnable: bool = False,
                 edge_mix_softmax: bool = True,
                 embed_source: str = "x2"):
        super(GENELink, self).__init__()
        self.num_head1 = num_head1
        self.num_head2 = num_head2
        self.device = device
        self.alpha = alpha
        self.type = type
        self.reduction = reduction

        #---------
        
        self.hybrid_linear = nn.Sequential(
            nn.Linear(2 * output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, 1)
        )
        
        # self.edge_alpha = nn.Parameter(torch.tensor(0.3))
        # self.edge_beta = nn.Parameter(torch.tensor(0.7))
        
        
        if edge_mix_learnable:
            self.edge_alpha = nn.Parameter(torch.tensor(edge_alpha_init, dtype=torch.float32))
            self.edge_beta  = nn.Parameter(torch.tensor(edge_beta_init,  dtype=torch.float32))
        else:
            self.register_buffer("edge_alpha", torch.tensor(edge_alpha_init, dtype=torch.float32))
            self.register_buffer("edge_beta",  torch.tensor(edge_beta_init,  dtype=torch.float32))
        self.edge_mix_learnable = edge_mix_learnable
        self.edge_mix_softmax   = edge_mix_softmax

        self.gate_linear = nn.Linear(2 * output_dim, 1)  


        self.embed_source = embed_source           
        #---------

        if self.reduction == 'mean':
            self.hidden1_dim = hidden1_dim
            self.hidden2_dim = hidden2_dim
        elif self.reduction == 'concate':
            self.hidden1_dim = num_head1*hidden1_dim 
            self.hidden2_dim = num_head2*hidden2_dim 

        
        self.ConvLayer1 = [AttentionLayer(
            input_dim, hidden1_dim, alpha) for _ in range(num_head1)]
        for i, attention in enumerate(self.ConvLayer1):
            self.add_module('ConvLayer1_AttentionHead{}'.format(i), attention)
        
        self.ConvLayer2 = [AttentionLayer(
            self.hidden1_dim, hidden2_dim, alpha) for _ in range(num_head2)]
        for i, attention in enumerate(self.ConvLayer2):
            self.add_module('ConvLayer2_AttentionHead{}'.format(i), attention)

        
        self.tf_linear1 = nn.Linear(hidden2_dim, hidden3_dim)
        self.target_linear1 = nn.Linear(hidden2_dim, hidden3_dim)

        
        self.tf_linear2 = nn.Linear(hidden3_dim, output_dim)
        self.target_linear2 = nn.Linear(hidden3_dim, output_dim) 

        if self.type == 'MLP':
            self.linear = nn.Linear(2*output_dim, 2)

        self.reset_parameters()

    def reset_parameters(self):
        for attention in self.ConvLayer1:
            attention.reset_parameters()

        for attention in self.ConvLayer2:
            attention.reset_parameters()

        nn.init.xavier_uniform_(self.tf_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.tf_linear2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.target_linear2.weight, gain=1.414)

    def encode(self, x, adj):  
        
        # if self.reduction == 'concate':
        #     x = torch.cat([att(x, adj) for att in self.ConvLayer1], dim=1)
        #     x = F.elu(x)
        # elif self.reduction == 'mean':
        #     x = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer1]), dim=0)
        #     x = F.elu(x)
        # else:
        #     raise TypeError

        # out = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer2]), dim=0)
        

        if self.reduction == 'concate':
            x1_out = torch.cat([att(x, adj) for att in self.ConvLayer1], dim=1)
            x1_out = F.elu(x1_out)
        elif self.reduction == 'mean':
            x1_out = torch.mean(torch.stack([att(x, adj) for att in self.ConvLayer1]), dim=0)
            x1_out = F.elu(x1_out)
        else:
            raise TypeError

        x2_out = torch.mean(torch.stack([att(x1_out, adj) for att in self.ConvLayer2]), dim=0)
        return x2_out, x1_out

    def decode(self, tf_embed, target_embed):  

        if self.type == 'Hybrid':
            dot_score = torch.sum(tf_embed * target_embed, dim=1, keepdim=True)  # [B,1]
            concat_input = torch.cat([tf_embed, target_embed], dim=1)            # [B,2d]
            mlp_score = self.hybrid_linear(concat_input)                         # [B,1]
            
            # score = self.edge_alpha * dot_score + self.edge_beta * mlp_score
            
            # score = gate * dot_score + (1 - gate) * mlp_score
            if self.edge_mix_softmax:
                w = torch.softmax(torch.stack([self.edge_alpha, self.edge_beta]), dim=0)  # 2×1
                wa, wb = w[0], w[1]
            else:
                
                wa, wb = self.edge_alpha, self.edge_beta
            score = wa * dot_score + wb * mlp_score
            return score
            

        if self.type == 'dot':
            prob = torch.mul(tf_embed, target_embed)
            prob = torch.sum(prob, dim=1).view(-1, 1)
            return prob
        elif self.type == 'cosine':
            prob = torch.cosine_similarity(
                tf_embed, target_embed, dim=1).view(-1, 1)
            return prob
        elif self.type == 'MLP':
            h = torch.cat([tf_embed, target_embed], dim=1)
            prob = self.linear(h)
            return prob
        else:
            raise TypeError(r'{} is not available'.format(self.type))
        
     
    

    def forward(self, x, adj, train_sample):

        embed,x1_out = self.encode(x, adj) 

        
        base = x1_out if self.embed_source == "x1" else embed

        tf_embed = self.tf_linear1(embed) 
        tf_embed = F.leaky_relu(tf_embed)
        tf_embed = F.dropout(tf_embed, p=0.01)
        tf_embed = self.tf_linear2(tf_embed) 
        tf_embed = F.leaky_relu(tf_embed) 

        target_embed = self.target_linear1(embed)
        target_embed = F.leaky_relu(target_embed)
        target_embed = F.dropout(target_embed, p=0.01)
        target_embed = self.target_linear2(target_embed)
        target_embed = F.leaky_relu(target_embed) 

        self.tf_ouput = tf_embed
        self.target_output = target_embed 

        train_tf = tf_embed[train_sample[:, 0]]
        train_target = target_embed[train_sample[:, 1]]
        pred = self.decode(train_tf, train_target) 

        return base, tf_embed, target_embed, pred

    def get_embedding(self):
        return self.tf_ouput, self.target_output  


class AttentionLayer(nn.Module):
    def __init__(self, input_dim, output_dim, alpha=0.2, bias=True):
        super(AttentionLayer, self).__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.alpha = alpha

        #h = x*weight 
        self.weight = nn.Parameter(
            torch.FloatTensor(self.input_dim, self.output_dim))
        self.weight_interact = nn.Parameter( 
            torch.FloatTensor(self.input_dim, self.output_dim))
        self.a = nn.Parameter(torch.zeros(size=(2*self.output_dim, 1)))
        
        
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(self.output_dim))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.weight_interact.data, gain=1.414)
        if self.bias is not None:
            self.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def _prepare_attentional_mechanism_input(self, x):

        Wh1 = torch.matmul(x, self.a[:self.output_dim, :])
        Wh2 = torch.matmul(x, self.a[self.output_dim:, :])
        e = F.leaky_relu(Wh1 + Wh2.T, negative_slope=self.alpha)
        return e

    def forward(self, x, adj):

        h = torch.matmul(x, self.weight)  # h = XW
        e = self._prepare_attentional_mechanism_input(h)

        #========================================
        
        #========================================
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj.to_dense() > 0, e, zero_vec)
        attention = F.softmax(attention, dim=1)

        attention = F.dropout(attention, training=self.training)
        h_pass = torch.matmul(attention, h)

        output_data = h_pass

        output_data = F.leaky_relu(output_data, negative_slope=self.alpha)
        output_data = F.normalize(output_data, p=2, dim=1)

        if self.bias is not None:
            output_data = output_data + self.bias

        return output_data
    # def forward(self, x, adj):
    #     h = torch.matmul(x, self.weight)
    #     e = self._prepare_attentional_mechanism_input(h)

    #     A = adj.to_dense().to(e.dtype)

    #     
    #     deg = A.sum(dim=1, keepdim=True)
    #     no_nbr = (deg == 0)
    #     if no_nbr.any():
    #         I = torch.eye(A.size(0), dtype=A.dtype, device=A.device)
    #         A = A + I * no_nbr.float()  

    #     mask = A > 0
    #     attn_logits = e + torch.log(A + 1e-8)
    #     attn_logits = attn_logits.masked_fill(~mask, float("-inf"))

    #     attention = torch.softmax(attn_logits, dim=1)
    #     attention = torch.nan_to_num(attention, nan=0.0) 
    #     h_pass = torch.matmul(attention, h)

    #     out = F.leaky_relu(h_pass, negative_slope=self.alpha)
    #     out = F.normalize(out, p=2, dim=1)
    #     if self.bias is not None:
    #         out = out + self.bias
    #     return out
