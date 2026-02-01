from src.preprocess import preprocess_data
from src.graph_builder import build_graph
from src.model import GNNEncoder
from src.train import train
from src.evaluate import evaluate
import torch

# Load and Preprocess
df = preprocess_data("data/financial_transactions.csv")
data, labels = build_graph(df)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data = data.to(device)

# Initialize CoLA Model
model = GNNEncoder(data.x.size(1), 64).to(device)

# Step 3 & 4 from your Research Proposal
train(model, data, epochs=300)
evaluate(model, data, labels, rounds=100)