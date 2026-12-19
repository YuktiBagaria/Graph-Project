import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

print("--- INITIALIZING THE 'BLACK BOX' LEARNED MODEL ---")

# ==========================================
# 1. CONFIG & DATA LOADING (NO 'A' MATRIX!)
# ==========================================
SEQ_LEN = 24
PRED_LEN = 1
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")

# We only load the features. No Distance, No Wind.
X_raw = np.load('data/X_tensor.npy') 
X_mean = np.mean(X_raw)
X_std = np.std(X_raw)
X_norm = (X_raw - X_mean) / X_std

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
train_loader = DataLoader(PollutionDataset(X_norm[:split_idx], SEQ_LEN, PRED_LEN), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(PollutionDataset(X_norm[split_idx:], SEQ_LEN, PRED_LEN), batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 2. THE LEARNED GRAPH ARCHITECTURE
# ==========================================
class STGNN_Learned(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim):
        super(STGNN_Learned, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        
        self.gru = nn.GRU(in_features, hidden_dim, batch_first=True)
        
        # THE MAGIC: A completely blank, learnable map
        # It starts as random noise, but PyTorch will optimize it.
        self.learned_adj = nn.Parameter(torch.rand(num_nodes, num_nodes))
        
        self.gcn_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.gcn_weight)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        batch_size = x.size(0)
        x_temp = x.permute(0, 2, 1, 3).contiguous().view(batch_size * self.num_nodes, SEQ_LEN, -1)
        _, h_n = self.gru(x_temp)
        h_n = h_n.view(batch_size, self.num_nodes, self.hidden_dim)
        
        # Softmax forces the learned connections to be between 0 and 1
        adj = F.softmax(self.learned_adj, dim=1)
        
        spatial_out = torch.einsum('vw, bwh -> bvh', adj, h_n) 
        spatial_out = torch.matmul(spatial_out, self.gcn_weight)
        spatial_out = torch.relu(spatial_out)
        
        out = self.fc(spatial_out)
        return out.unsqueeze(1)

model = STGNN_Learned(num_nodes=30, in_features=1, hidden_dim=64).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 3. TRAINING LOOP
# ==========================================
print("\nStarting Training (Watch it learn its own map)...")
for epoch in range(EPOCHS):
    model.train()
    batch_losses = []
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        output = model(batch_x) # Notice we don't pass an 'A' matrix here!
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {np.mean(batch_losses):.4f}")

# ==========================================
# 4. TESTING, SAVING & MEGA-VISUALIZATION
# ==========================================
print("\n--- FINAL TEST PHASE ---")
model.eval()
predictions = []
actuals = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        output = model(batch_x)
        pred_val = (output.cpu().numpy() * X_std) + X_mean
        act_val = (batch_y.numpy() * X_std) + X_mean
        predictions.append(pred_val)
        actuals.append(act_val)

predictions = np.concatenate(predictions, axis=0)
actuals = np.concatenate(actuals, axis=0)

test_rmse_learned = np.sqrt(np.mean((predictions - actuals)**2))

print(f"Saving results to data folder...")
np.save('data/preds_learned.npy', predictions)

print("\n" + "="*40)
print(f"LEARNED MODEL TEST RMSE: {test_rmse_learned:.2f} µg/m³")
print("="*40 + "\n")

# --- THE MASTER COMPARISON GRAPH ---
station_idx = 0 
plt.figure(figsize=(16, 7))

# Ground Truth
plt.plot(actuals[:100, 0, station_idx, 0], label='Actual PM2.5', color='black', linewidth=3)

# Load other models for the ultimate showdown
try:
    dist_preds = np.load('data/preds_distance.npy')
    wind_preds = np.load('data/preds_wind.npy')
    plt.plot(dist_preds[:100, 0, station_idx, 0], label=f'Model 1 (Distance)', color='#3498db', linestyle=':', linewidth=2)
    plt.plot(wind_preds[:100, 0, station_idx, 0], label=f'Model 2 (Wind)', color='#2ecc71', linestyle='-.', linewidth=2)
except Exception as e:
    print(f"Notice: Previous models not loaded for comparison ({e}).")

# Learned Model
plt.plot(predictions[:100, 0, station_idx, 0], label=f'Model 3 (Learned AI)', color='#e74c3c', linewidth=2.5)

plt.title(f'The Triple Audit: Distance vs. Wind vs. Learned AI\n(Station: {station_idx})', fontsize=16, fontweight='bold')
plt.xlabel('Time (Hours into Test Set)', fontsize=12)
plt.ylabel('PM2.5 Concentration (µg/m³)', fontsize=12)
plt.legend(loc='upper right', fontsize=11, frameon=True, shadow=True)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('data/master_comparison.png', dpi=300)
print("Done. Open 'data/master_comparison.png' to see the final showdown!")