# dataset.py
import torch
from torch_geometric.data import InMemoryDataset, Data
import numpy as np

class GraphParamDataset(InMemoryDataset):
    """
    Loads dataset saved by data_gen.py:
    file contains {'graphs': graphs, 'p': p, 'label_mean': mean, 'label_std': std}
    """
    def __init__(self, root='data', data_file='data/graphs.pt'):
        super().__init__(root)
        obj = torch.load(data_file)
        graphs = obj['graphs']
        self.p = obj.get('p', 2)
        self.label_mean = obj.get('label_mean', None)
        self.label_std = obj.get('label_std', None)
        data_list = []
        for g in graphs:
            n = g['n']
            edge_index_list = []
            for u, v in g['edges']:
                edge_index_list.append([u, v]); edge_index_list.append([v, u])
            if len(edge_index_list) == 0:
                edge_index = torch.empty((2,0), dtype=torch.long)
            else:
                edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            x = torch.tensor(g['node_feat'], dtype=torch.float)
            y = torch.tensor(g['label'], dtype=torch.float).unsqueeze(0)
            if self.label_mean is not None and self.label_std is not None:
                mean = torch.tensor(self.label_mean, dtype=torch.float).unsqueeze(0)
                std = torch.tensor(self.label_std, dtype=torch.float).unsqueeze(0)
                y_scaled = (y - mean) / std
                data = Data(x=x, edge_index=edge_index, y=y_scaled)
            else:
                data = Data(x=x, edge_index=edge_index, y=y)
            data_list.append(data)
        self.data, self.slices = self.collate(data_list)

    def get_p(self):
        return self.p

    def get_label_stats(self):
        return self.label_mean, self.label_std
