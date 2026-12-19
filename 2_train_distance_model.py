import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

print("--- INITIALIZING PYTORCH DISTANCE MODEL ---")

# ==========================================
# 1. HYPERPARAMETERS & CONFIG
# ==========================================
SEQ_LEN = 24       # Use past 24 hours to predict...
PRED_LEN = 1       # ...the next 1 hour
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

# Use GPU if available, otherwise CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")

# ==========================================
# 2. DATA LOADING & WINDOWING
# ==========================================
print("Loading Tensors...")
X_raw = np.load('data/X_tensor.npy') # (4369, 30, 1)
A_raw = np.load('data/A_dist.npy')   # (30, 30)

# Normalize the PM2.5 data (Crucial for Neural Networks)
X_mean = np.mean(X_raw)
X_std = np.std(X_raw)
X_norm = (X_raw - X_mean) / X_std

# Convert Graph to PyTorch Tensor
A_tensor = torch.FloatTensor(A_raw).to(device)

class PollutionDataset(Dataset):
    def __init__(self, data, seq_len, pred_len):
        self.data = data
        self.seq_len = seq_len
        self.pred_len = pred_len
        
    def __len__(self):
        return len(self.data) - self.seq_len - self.pred_len
        
    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + self.seq_len : idx + self.seq_len + self.pred_len]
        return torch.FloatTensor(x), torch.FloatTensor(y)

# Split Data (70% Train, 30% Test)
split_idx = int(len(X_norm) * 0.7)
train_data = X_norm[:split_idx]
test_data = X_norm[split_idx:]

train_dataset = PollutionDataset(train_data, SEQ_LEN, PRED_LEN)
test_dataset = PollutionDataset(test_data, SEQ_LEN, PRED_LEN)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. THE SPATIO-TEMPORAL GNN ARCHITECTURE
# ==========================================
class STGNN_Distance(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim):
        super(STGNN_Distance, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        
        # Temporal Feature Extraction
        self.gru = nn.GRU(in_features, hidden_dim, batch_first=True)
        
        # Spatial Graph Convolution
        self.gcn_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.gcn_weight)
        
        # Output Prediction Layer
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj):
        # x shape: (Batch, Time, Nodes, Features) -> e.g., (32, 24, 30, 1)
        batch_size = x.size(0)
        
        # 1. TEMPORAL PASS (Process each node's history)
        # Reshape to (Batch * Nodes, Time, Features)
        x_temp = x.permute(0, 2, 1, 3).contiguous().view(batch_size * self.num_nodes, SEQ_LEN, -1)
        _, h_n = self.gru(x_temp) # h_n shape: (1, Batch*Nodes, Hidden)
        
        # Reshape back to (Batch, Nodes, Hidden)
        h_n = h_n.view(batch_size, self.num_nodes, self.hidden_dim)
        
        # 2. SPATIAL PASS (Pass messages across the Distance Graph)
        # adj shape: (Nodes, Nodes)
        # Multiply Graph * HiddenStates * Weights
        spatial_out = torch.einsum('vw, bwh -> bvh', adj, h_n) 
        spatial_out = torch.matmul(spatial_out, self.gcn_weight)
        spatial_out = torch.relu(spatial_out)
        
        # 3. PREDICTION
        out = self.fc(spatial_out) # Shape: (Batch, Nodes, 1)
        return out.unsqueeze(1)    # Shape: (Batch, 1, Nodes, 1) to match target Y

model = STGNN_Distance(num_nodes=30, in_features=1, hidden_dim=64).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. TRAINING LOOP
# ==========================================
print("\nStarting Training...")
train_losses = []

for epoch in range(EPOCHS):
    model.train()
    batch_losses = []
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        
        optimizer.zero_grad()
        output = model(batch_x, A_tensor)
        
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        
        batch_losses.append(loss.item())
        
    avg_loss = np.mean(batch_losses)
    train_losses.append(avg_loss)
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss (MSE): {avg_loss:.4f}")

# ==========================================
# 5. TESTING & VISUALIZATION
# ==========================================
print("\nGenerating Test Predictions...")
model.eval()
predictions = []
actuals = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        output = model(batch_x, A_tensor)
        
        # Move back to CPU and un-normalize
        pred_val = (output.cpu().numpy() * X_std) + X_mean
        act_val = (batch_y.numpy() * X_std) + X_mean
        
        predictions.append(pred_val)
        actuals.append(act_val)

# Flatten arrays
predictions = np.concatenate(predictions, axis=0)
actuals = np.concatenate(actuals, axis=0)

# Calculate Metric
test_rmse = np.sqrt(np.mean((predictions - actuals)**2))
print(f"--- FINAL TEST RMSE: {test_rmse:.2f} µg/m³ ---")
np.save('data/preds_distance.npy', predictions)
# VISUALIZE: Let's plot Station 0 (e.g., Alipur) for the first 100 test hours
station_idx = 0 
plt.figure(figsize=(12, 5))
# [:, 0, station_idx, 0] targets all batches, 1st predict hour, specific station, 1st feature
plt.plot(actuals[:100, 0, station_idx, 0], label='Actual PM2.5', color='black', linewidth=2)
plt.plot(predictions[:100, 0, station_idx, 0], label='Distance Model Predict', color='blue', linestyle='--')
plt.title(f'Distance Model: PM2.5 Prediction (Station Index {station_idx})')
plt.xlabel('Hours into Test Set')
plt.ylabel('PM2.5 Concentration')
plt.legend()
plt.grid(True)
plt.savefig('data/distance_model_result.png')
print("Saved prediction graph to data/distance_model_result.png")