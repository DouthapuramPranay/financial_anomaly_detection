import torch
import torch.nn.functional as F
from src.utils import corrupt_features

def train(model, data, epochs=300, lr=0.0005):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        z = model(data.x, data.edge_index)
        
        # Hard Negatives: Only shuffle 30% of features to make it a difficult task
        x_neg = 0.7 * data.x + 0.3 * corrupt_features(data.x)
        z_neg = model(x_neg, data.edge_index)

        pos_scores = model.score(z, z)
        neg_scores = model.score(z, z_neg)

        # Force a gap (margin) between normal and anomalous scores
        target = torch.ones_like(pos_scores)
        loss = F.margin_ranking_loss(pos_scores, neg_scores, target, margin=0.6)
        
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0:
            print(f"Epoch {epoch:03d} | Margin Loss: {loss.item():.4f}")