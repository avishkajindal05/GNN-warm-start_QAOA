# gnn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GraphConv, global_mean_pool, global_add_pool, global_max_pool

POOL_MAP = {
    'mean': global_mean_pool,
    'add': global_add_pool,
    'max': global_max_pool
}

class GNNParamPredictor(nn.Module):
    def __init__(self, in_channels=5, hidden=128, out_dim=4, conv_type='gcn', pool='mean', dropout=0.2, use_bn=True):
        super().__init__()
        conv_type = conv_type.lower()
        if conv_type == 'gcn':
            Conv = GCNConv
        elif conv_type == 'gat':
            Conv = GATConv
        else:
            Conv = GraphConv

        self.conv1 = Conv(in_channels, hidden)
        self.conv2 = Conv(hidden, hidden)
        self.conv3 = Conv(hidden, hidden)
        self.use_bn = use_bn
        if use_bn:
            self.bn1 = nn.BatchNorm1d(hidden)
            self.bn2 = nn.BatchNorm1d(hidden)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden, max(64, hidden//2))
        self.fc2 = nn.Linear(max(64, hidden//2), out_dim)
        self.pool_fn = POOL_MAP.get(pool, global_mean_pool)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index))
        if self.use_bn:
            x = self.bn1(x)
        x = self.dropout(x)
        x = F.relu(self.conv2(x, edge_index))
        if self.use_bn:
            x = self.bn2(x)
        x = self.dropout(x)
        x = F.relu(self.conv3(x, edge_index))
        x = self.pool_fn(x, batch)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        return out
