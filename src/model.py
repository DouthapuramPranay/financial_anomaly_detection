import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GNNEncoder(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        # 4-head GAT to capture complex multi-step financial relationships
        self.conv1 = GATConv(in_dim, hidden_dim, heads=4, concat=True)
        self.conv2 = GATConv(hidden_dim * 4, hidden_dim, heads=1, concat=False)
        
        # Bilinear Discriminator for "Agreement Scoring"
        self.discriminator = torch.nn.Bilinear(hidden_dim, hidden_dim, 1)

    def forward(self, x, edge_index):
        h = F.elu(self.conv1(x, edge_index))
        h = self.conv2(h, edge_index)
        return h

    def score(self, z_target, z_context):
        # High score = Fits the neighborhood (Normal)
        # Low score = Outlier (Anomaly)
        return self.discriminator(z_target, z_context).squeeze()