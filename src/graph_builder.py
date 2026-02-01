import torch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

def build_graph(df):
    accounts = pd.unique(df[['sender_account','receiver_account']].values.ravel())
    acc_map = {acc: i for i, acc in enumerate(accounts)}
    num_nodes = len(accounts)

    df['sid'] = df['sender_account'].map(acc_map)
    df['rid'] = df['receiver_account'].map(acc_map)

    edge_index = torch.tensor(np.array([
        np.concatenate([df.sid.values, df.rid.values]),
        np.concatenate([df.rid.values, df.sid.values])
    ]), dtype=torch.long)

    # FEATURE ENGINEERING: Structural Degree
    # Fraudsters often have very high connection counts
    counts = df['sender_account'].value_counts().reindex(accounts).fillna(0).values

    feature_cols = ['amount_ngn', 'velocity_score', 'spending_deviation_score', 'geo_anomaly_score']
    agg_features = df.groupby('sid')[feature_cols].mean().reindex(range(num_nodes)).fillna(0).values
    
    # Combined: Attributes + Network Structure
    combined = np.column_stack([agg_features, counts])
    x = torch.tensor(StandardScaler().fit_transform(combined), dtype=torch.float)

    labels = np.zeros(num_nodes)
    fraud_indices = df[df['is_fraud'] == 1]['sid'].unique()
    labels[fraud_indices] = 1

    return Data(x=x, edge_index=edge_index), labels