import torch

def corrupt_features(x):
    idx = torch.randperm(x.size(0))
    return x[idx]
