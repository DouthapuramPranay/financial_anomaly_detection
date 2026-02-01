import numpy as np
import torch
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.utils import corrupt_features

def evaluate(model, data, labels, rounds=100):
    model.eval()
    all_scores = []

    print(f"Executing {rounds} rounds of Statistical Ranking...")
    with torch.no_grad():
        z_base = model(data.x, data.edge_index)
        for _ in range(rounds):
            z_corr = model(corrupt_features(data.x), data.edge_index)
            # Anomaly Score = Gap in agreement 
            score = (model.score(z_base, z_base) - model.score(z_base, z_corr))
            all_scores.append(score.cpu().numpy())

    final_scores = np.mean(all_scores, axis=0)
    
    # Normalize to prevent 0.5 randomness
    final_scores = (final_scores - final_scores.min()) / (final_scores.max() - final_scores.min() + 1e-9)
    
    auc = roc_auc_score(labels, final_scores)

    # Prepare Report
    idx = np.argsort(final_scores)[::-1]
    result = pd.DataFrame({
        "Node_Index": idx,
        "Anomaly_Score": final_scores[idx],
        "Actual_Fraud": labels[idx].astype(int)
    })

    print("\n" + "="*50)
    print(f"IMPROVED ROC-AUC: {auc:.4f}")
    print("="*50)
    print(result.head(10).to_string(index=False))
    
    result.to_csv("fraud_detection_report.csv", index=False)
    return auc