import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

print("--- INITIALIZING PYTORCH PHYSICS (WIND) MODEL ---")

# ==========================================
# 1. HYPERPARAMETERS & CONFIG
# ==========================================
SEQ_LEN = 24
PRED_LEN = 1
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")

# ==========================================
# 2. DATA LOADING & WINDOWING
# ==========================================
print("Loading Tensors...")
X_raw = np.load('data/X_tensor.npy') 
# FIX: Load the WIND graph here
A_raw = np.load('data/A_wind.npy')   

X_mean = np.mean(X_raw)
X_std = np.std(X_raw)
X_norm = (X_raw - X_mean) / X_std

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
class STGNN_Physics(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim):
        super(STGNN_Physics, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.gru = nn.GRU(in_features, hidden_dim, batch_first=True)
        self.gcn_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.gcn_weight)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, adj):
        batch_size = x.size(0)
        x_temp = x.permute(0, 2, 1, 3).contiguous().view(batch_size * self.num_nodes, SEQ_LEN, -1)
        _, h_n = self.gru(x_temp)
        h_n = h_n.view(batch_size, self.num_nodes, self.hidden_dim)
        
        # Physics-informed spatial pass
        spatial_out = torch.einsum('vw, bwh -> bvh', adj, h_n) 
        spatial_out = torch.matmul(spatial_out, self.gcn_weight)
        spatial_out = torch.relu(spatial_out)
        
        out = self.fc(spatial_out)
        return out.unsqueeze(1)

model = STGNN_Physics(num_nodes=30, in_features=1, hidden_dim=64).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. TRAINING LOOP
# ==========================================
print("\nStarting Training...")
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
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss (MSE): {np.mean(batch_losses):.4f}")
# ==========================================
# 5. TESTING & VISUALIZATION (PHYSICS MODEL)
# ==========================================
print("\n--- FINAL TEST PHASE ---")
model.eval()
predictions = []
actuals = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        output = model(batch_x, A_tensor)
        
        pred_val = (output.cpu().numpy() * X_std) + X_mean
        act_val = (batch_y.numpy() * X_std) + X_mean
        
        predictions.append(pred_val)
        actuals.append(act_val)

predictions = np.concatenate(predictions, axis=0)
actuals = np.concatenate(actuals, axis=0)

# Calculate RMSE
test_rmse_wind = np.sqrt(np.mean((predictions - actuals)**2))

# --- BULLETPROOF SAVING ---
print(f"Saving results to data folder...")
np.save('data/preds_wind.npy', predictions)
print("Saved: preds_wind.npy")
np.save('data/actuals.npy', actuals)
print("Saved: actuals.npy")

# Re-print RMSE clearly
print("\n" + "="*40)
print(f"WIND MODEL TEST RMSE: {test_rmse_wind:.2f} µg/m³")
print("="*40 + "\n")

# --- COMPARISON GRAPH ---
station_idx = 0 
plt.figure(figsize=(14, 6))
plt.plot(actuals[:100, 0, station_idx, 0], label='Actual PM2.5', color='black', linewidth=2, alpha=0.8)
plt.plot(predictions[:100, 0, station_idx, 0], label='Physics (Wind) Model', color='#2ecc71', linewidth=2)

try:
    dist_preds = np.load('data/preds_distance.npy')
    plt.plot(dist_preds[:100, 0, station_idx, 0], label='Baseline (Distance) Model', color='#3498db', linestyle=':', linewidth=1.5)
except:
    print("Notice: Distance predictions file not found. Graph will only show Wind.")

plt.title(f'Scientific Audit: Physics-Informed vs. Distance-Based Prediction\n(RMSE: {test_rmse_wind:.2f})', fontsize=14)
plt.xlabel('Time (Hours)', fontsize=12)
plt.ylabel('PM2.5 (µg/m³)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('data/wind_model_comparison.png', dpi=300)
print("Done. Check your 'data' folder for the .npy files and the graph.")
# --- ENHANCED VISUALIZATION ---
station_idx = 0 
plt.figure(figsize=(14, 6))

plt.plot(actuals[:100, 0, station_idx, 0], label='Actual PM2.5', color='black', linewidth=2, alpha=0.8)
plt.plot(predictions[:100, 0, station_idx, 0], label='Physics (Wind) Model', color='#2ecc71', linewidth=2)

# Overlay Distance Baseline
try:
    dist_preds = np.load('data/preds_distance.npy')
    plt.plot(dist_preds[:100, 0, station_idx, 0], label='Baseline (Distance) Model', color='#3498db', linestyle=':', linewidth=1.5)
except FileNotFoundError:
    print("Baseline file 'data/preds_distance.npy' not found. Ensure script 2 was run.")

plt.title(f'Scientific Audit: Physics-Informed vs. Distance-Based Prediction\nStation Index: {station_idx}', fontsize=14)
plt.xlabel('Time (Hours)', fontsize=12)
plt.ylabel('PM2.5 (µg/m³)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('data/wind_model_comparison.png', dpi=300)
print("Done. Comparison graph saved to data/wind_model_comparison.png")