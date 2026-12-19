import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader

print("--- INITIATING SCRIPT 7: MASTER RESULTS & STRESS TEST ENGINE ---")

# ==========================================
# 1. SETUP & DATA
# ==========================================
SEQ_LEN = 24
PRED_LEN = 1
BATCH_SIZE = 32
EPOCHS = 10 # Fast warm-up for identical apples-to-apples comparison
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

X_raw = np.load('data/X_tensor.npy') 
A_dist = np.load('data/A_dist.npy')
A_wind = np.load('data/A_wind.npy')

X_mean = np.mean(X_raw)
X_std = np.std(X_raw)
X_norm = (X_raw - X_mean) / X_std

T_dist = torch.FloatTensor(A_dist).to(device)
T_wind = torch.FloatTensor(A_wind).to(device)

class PollutionDataset(Dataset):
    def __init__(self, data): self.data = data
    def __len__(self): return len(self.data) - SEQ_LEN - PRED_LEN
    def __getitem__(self, idx):
        return torch.FloatTensor(self.data[idx : idx+SEQ_LEN]), torch.FloatTensor(self.data[idx+SEQ_LEN : idx+SEQ_LEN+PRED_LEN])

split_idx = int(len(X_norm) * 0.7)
train_loader = DataLoader(PollutionDataset(X_norm[:split_idx]), batch_size=BATCH_SIZE, shuffle=True)

# The 3 Test Environments
test_data_normal = X_norm[split_idx:].copy()

# Environment B: Sensor Blackout (3 central stations die, outputting extreme noise)
test_data_blackout = test_data_normal.copy()
test_data_blackout[:, [5, 12, 20], :] = -5.0 

# Environment C: OOD Spike (Massive sudden pollution event on 5 stations)
test_data_spike = test_data_normal.copy()
test_data_spike[:, [0, 1, 2, 3, 4], :] += 4.0 

# ==========================================
# 2. MODEL ARCHITECTURES
# ==========================================
class BaseGNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 64, batch_first=True)
        self.gcn_weight = nn.Parameter(torch.FloatTensor(64, 64))
        nn.init.xavier_uniform_(self.gcn_weight)
        self.fc = nn.Linear(64, 1)

    def forward_pass(self, x, adj):
        b = x.size(0)
        x_t = x.permute(0, 2, 1, 3).contiguous().view(b * 30, SEQ_LEN, -1)
        _, h_n = self.gru(x_t)
        h_n = h_n.view(b, 30, 64)
        s_out = torch.relu(torch.matmul(torch.einsum('vw, bwh -> bvh', adj, h_n), self.gcn_weight))
        return self.fc(s_out).unsqueeze(1)

class M1_Distance(BaseGNN):
    def forward(self, x): return self.forward_pass(x, T_dist)

class M2_Wind(BaseGNN):
    def forward(self, x): return self.forward_pass(x, T_wind)

class M3_Learned(BaseGNN):
    def __init__(self):
        super().__init__()
        self.learned_adj = nn.Parameter(torch.rand(30, 30))
    def forward(self, x): return self.forward_pass(x, F.softmax(self.learned_adj, dim=1))

class M4_Fusion(BaseGNN):
    def __init__(self):
        super().__init__()
        self.alpha, self.beta, self.gamma = nn.Parameter(torch.tensor(0.33)), nn.Parameter(torch.tensor(0.33)), nn.Parameter(torch.tensor(0.33))
        self.learned_adj = nn.Parameter(torch.rand(30, 30))
    def forward(self, x):
        fused = torch.relu((self.alpha * T_dist) + (self.beta * T_wind) + (self.gamma * F.softmax(self.learned_adj, dim=1)))
        return self.forward_pass(x, fused)

# ==========================================
# 3. FAST TRAINING & EVAL FUNCTION
# ==========================================
print("\n[1/4] Synchronized Training of All 4 Models...")
models = [M1_Distance().to(device), M2_Wind().to(device), M3_Learned().to(device), M4_Fusion().to(device)]
names = ["Distance", "Wind", "Learned", "Fusion"]
colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
optimizers = [torch.optim.Adam(m.parameters(), lr=0.002) for m in models]

for epoch in range(EPOCHS):
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        for i in range(4):
            optimizers[i].zero_grad()
            loss = nn.MSELoss()(models[i](batch_x), batch_y)
            loss.backward()
            optimizers[i].step()

def evaluate(model, data):
    model.eval()
    loader = DataLoader(PollutionDataset(data), batch_size=BATCH_SIZE, shuffle=False)
    preds, acts = [], []
    with torch.no_grad():
        for bx, by in loader:
            preds.append((model(bx.to(device)).cpu().numpy() * X_std) + X_mean)
            acts.append((by.numpy() * X_std) + X_mean)
    p = np.concatenate(preds, axis=0).flatten()
    a = np.concatenate(acts, axis=0).flatten()
    rmse = np.sqrt(np.mean((p - a)**2))
    # Risk Flip: Actual > 120 (Severe), but Model < 90 (Safe/Moderate)
    risk_flips = np.sum((p < 90) & (a > 120))
    return rmse, risk_flips

# ==========================================
# 4. COLLECTING METRICS
# ==========================================
print("[2/4] Executing Stress Tests & Collecting Metrics...")
results = {
    "normal_rmse": [], "blackout_rmse": [], "spike_rmse": [],
    "blackout_flips": [], "spike_flips": []
}

for m in models:
    n_rmse, _ = evaluate(m, test_data_normal)
    b_rmse, b_flips = evaluate(m, test_data_blackout)
    s_rmse, s_flips = evaluate(m, test_data_spike)
    
    results["normal_rmse"].append(n_rmse)
    results["blackout_rmse"].append(b_rmse)
    results["spike_rmse"].append(s_rmse)
    results["blackout_flips"].append(b_flips)
    results["spike_flips"].append(s_flips)

# ==========================================
# 5. GENERATING VISUALIZATIONS
# ==========================================
print("[3/4] Generating Paper-Ready Visualizations...")

# VISUALIZATION 1: Pre/Post Stress RMSE Comparison
x = np.arange(len(names))
width = 0.25
plt.figure(figsize=(12, 6))
plt.bar(x - width, results["normal_rmse"], width, label='Normal Weather', color='#95a5a6', edgecolor='black')
plt.bar(x, results["blackout_rmse"], width, label='Sensor Blackout', color='#e67e22', edgecolor='black')
plt.bar(x + width, results["spike_rmse"], width, label='Pollution Spike', color='#c0392b', edgecolor='black')
plt.ylabel('RMSE Error (Lower is Better)')
plt.title('Model Accuracy: Before and During Stress Events')
plt.xticks(x, names, fontweight='bold')
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('data/7a_rmse_comparison.png', dpi=300)

# VISUALIZATION 2: Sparsity Degradation Curve
drop_pcts = [0, 10, 20, 30, 40, 50]
curve_data = {name: [] for name in names}
for pct in drop_pcts:
    num_drop = int((pct / 100) * 30)
    temp_data = test_data_normal.copy()
    if num_drop > 0:
        dead_sensors = np.random.choice(30, num_drop, replace=False)
        temp_data[:, dead_sensors, :] = -5.0 
    for i in range(4):
        rmse, _ = evaluate(models[i], temp_data)
        curve_data[names[i]].append(rmse)

plt.figure(figsize=(10, 6))
for i in range(4):
    plt.plot(drop_pcts, curve_data[names[i]], label=names[i], color=colors[i], marker='o', linewidth=2.5)
plt.title('Hardware Robustness: Network Sparsity Tolerance')
plt.xlabel('Percentage of Sensors Offline (%)')
plt.ylabel('RMSE Error')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig('data/7b_sparsity_degradation.png', dpi=300)

# VISUALIZATION 3: Clinical Risk Flips
plt.figure(figsize=(10, 6))
bars = plt.bar(names, results["spike_flips"], color=colors, edgecolor='black')
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + (max(results["spike_flips"])*0.02), f'{int(yval)}', ha='center', va='bottom', fontweight='bold')
plt.title('Health Policy Impact: Clinical Risk Flips During Crisis')
plt.ylabel('Fatal Misses (Predicted < 90 when Actual > 120)')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.savefig('data/7c_risk_flips.png', dpi=300)

# ==========================================
# 6. TERMINAL RESULTS TABLE
# ==========================================
print("[4/4] Final Results Table Generated.\n")
print("="*90)
print(f"{'MODEL':<15} | {'NORMAL RMSE':<12} | {'BLACKOUT RMSE':<15} | {'SPIKE RMSE':<12} | {'RISK FLIPS (FATAL)'}")
print("="*90)
for i in range(4):
    print(f"{names[i]:<15} | {results['normal_rmse'][i]:<12.2f} | {results['blackout_rmse'][i]:<15.2f} | {results['spike_rmse'][i]:<12.2f} | {results['spike_flips'][i]}")
print("="*90)
print("\n--> Images saved: 7a_rmse_comparison.png, 7b_sparsity_degradation.png, 7c_risk_flips.png")