import os
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.io
import numpy as np

# Load data from MATLAB
def load_matlab_data(folder):
    datasets = []
    for file in os.listdir(folder):
        if file.endswith(".mat"):
            data = scipy.io.loadmat(os.path.join(folder, file))
            x = torch.tensor(data['node_coords'], dtype=torch.float)  # Node features
            connectivity = data['connectivity'] - 1  # Convert to zero-based index
            edge_index = torch.tensor(connectivity, dtype=torch.long)
            y = torch.tensor(data['disp_results'], dtype=torch.float)  # Target values

            # Create adjacency matrix from edge index
            num_nodes = x.shape[0]
            adj_matrix = torch.zeros((num_nodes, num_nodes), dtype=torch.float)
            for i, j in edge_index:
                adj_matrix[i, j] = 1
                adj_matrix[j, i] = 1  # Assuming undirected graph

            datasets.append((x, adj_matrix, y))
    return datasets

# Define GNN model
class GNNModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNNModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, adj):
        # First layer with message passing
        h = torch.matmul(adj, x)  # Aggregate neighbor information
        h = self.fc1(h)
        h = torch.relu(h)

        # Second layer with message passing
        h = torch.matmul(adj, h)  # Aggregate neighbor information again
        h = self.fc2(h)
        return h

# Load dataset and initialize model
datasets = load_matlab_data('./data')
model = GNNModel(input_dim=2, hidden_dim=16, output_dim=2)
optimizer = optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# Training loop
for epoch in range(100):
    epoch_loss = 0
    for x, adj, y in datasets:
        optimizer.zero_grad()
        pred = model(x, adj)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {epoch_loss / len(datasets):.4f}")
