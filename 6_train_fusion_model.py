import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

print("--- INITIALIZING TRIPLE FUSION MODEL (PHYSICS + AI) ---")

# ==========================================
# 1. CONFIG & DATA LOADING
# ==========================================
SEQ_LEN = 24
PRED_LEN = 1
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using Device: {device}")

# Load Data and Physics Graphs
X_raw = np.load('data/X_tensor.npy') 
A_dist = np.load('data/A_dist.npy')
A_wind = np.load('data/A_wind.npy')

X_mean = np.mean(X_raw)
X_std = np.std(X_raw)
X_norm = (X_raw - X_mean) / X_std

# Send physics graphs to GPU/CPU
T_dist = torch.FloatTensor(A_dist).to(device)
T_wind = torch.FloatTensor(A_wind).to(device)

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
# 2. THE FUSION ARCHITECTURE
# ==========================================
class STGNN_Fusion(nn.Module):
    def __init__(self, num_nodes, in_features, hidden_dim):
        super(STGNN_Fusion, self).__init__()
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        
        self.gru = nn.GRU(in_features, hidden_dim, batch_first=True)
        
        # THE FUSION MAGIC: 3 Learnable Weights and 1 Learnable Map
        # It starts by trusting Geography, Wind, and Itself equally (33% each)
        self.alpha = nn.Parameter(torch.tensor(0.33)) # Weight for Distance
        self.beta = nn.Parameter(torch.tensor(0.33))  # Weight for Wind
        self.gamma = nn.Parameter(torch.tensor(0.33)) # Weight for AI's own logic
        self.learned_adj = nn.Parameter(torch.rand(num_nodes, num_nodes))
        
        self.gcn_weight = nn.Parameter(torch.FloatTensor(hidden_dim, hidden_dim))
        nn.init.xavier_uniform_(self.gcn_weight)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, a_dist, a_wind):
        batch_size = x.size(0)
        x_temp = x.permute(0, 2, 1, 3).contiguous().view(batch_size * self.num_nodes, SEQ_LEN, -1)
        _, h_n = self.gru(x_temp)
        h_n = h_n.view(batch_size, self.num_nodes, self.hidden_dim)
        
        # Create the learned component safely (0 to 1)
        a_learned = F.softmax(self.learned_adj, dim=1)
        
        # Fuse Physics with AI dynamically
        fused_adj = (self.alpha * a_dist) + (self.beta * a_wind) + (self.gamma * a_learned)
        fused_adj = torch.relu(fused_adj) # Prevent negative connections
        
        spatial_out = torch.einsum('vw, bwh -> bvh', fused_adj, h_n) 
        spatial_out = torch.matmul(spatial_out, self.gcn_weight)
        spatial_out = torch.relu(spatial_out)
        
        out = self.fc(spatial_out)
        return out.unsqueeze(1)

model = STGNN_Fusion(num_nodes=30, in_features=1, hidden_dim=64).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 3. TRAINING LOOP
# ==========================================
print("\nTraining Fusion Model (Balancing Physics and AI)...")
for epoch in range(EPOCHS):
    model.train()
    batch_losses = []
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        output = model(batch_x, T_dist, T_wind)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        batch_losses.append(loss.item())
    print(f"Epoch [{epoch+1}/{EPOCHS}] | Train Loss: {np.mean(batch_losses):.4f}")

# ==========================================
# 4. TESTING & SAVING FOR STRESS TESTS
# ==========================================
print("\n--- FINAL TEST PHASE ---")
model.eval()
predictions = []
actuals = []

with torch.no_grad():
    for batch_x, batch_y in test_loader:
        batch_x = batch_x.to(device)
        output = model(batch_x, T_dist, T_wind)
        pred_val = (output.cpu().numpy() * X_std) + X_mean
        act_val = (batch_y.numpy() * X_std) + X_mean
        predictions.append(pred_val)
        actuals.append(act_val)

predictions = np.concatenate(predictions, axis=0)
actuals = np.concatenate(actuals, axis=0)

test_rmse_fusion = np.sqrt(np.mean((predictions - actuals)**2))
np.save('data/preds_fusion.npy', predictions)

# CRITICAL FOR STRESS TEST: Save the actual PyTorch model weights
torch.save(model.state_dict(), 'data/fusion_model.pt')

print("\n" + "="*50)
print(f"FUSION MODEL TEST RMSE: {test_rmse_fusion:.2f} µg/m³")
print(f"Learned Alpha (Geography Weight): {model.alpha.item():.3f}")
print(f"Learned Beta  (Wind Weight):      {model.beta.item():.3f}")
print(f"Learned Gamma (Black-Box Weight): {model.gamma.item():.3f}")
print("="*50 + "\n")

# --- FUSION VISUALIZATION ---
station_idx = 0 
plt.figure(figsize=(14, 6))

plt.plot(actuals[:100, 0, station_idx, 0], label='Actual PM2.5', color='black', linewidth=2.5, alpha=0.8)
plt.plot(predictions[:100, 0, station_idx, 0], label='Fusion Model (Physics + AI)', color='#9b59b6', linewidth=2)

plt.title(f'Fusion Model Prediction vs Ground Truth\n(RMSE: {test_rmse_fusion:.2f})', fontsize=14, fontweight='bold')
plt.xlabel('Time (Hours)', fontsize=12)
plt.ylabel('PM2.5 (µg/m³)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('data/fusion_model_result.png', dpi=300)
print("Saved: data/fusion_model_result.png")
print("Model saved successfully. READY FOR STRESS TESTS.")