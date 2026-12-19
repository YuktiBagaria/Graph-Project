import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn.functional as F
import networkx as nx
import os

print("--- GENERATING PAPER-READY TOPOLOGY VISUALIZATIONS ---")

# Ensure output directory exists
os.makedirs('data', exist_ok=True)

# ==========================================
# 1. LOAD DATA
# ==========================================
print("Loading matrices and metadata...")
A_dist = np.load('data/A_dist.npy')
A_wind = np.load('data/A_wind.npy')
meta = pd.read_csv('data/final_station_metadata.csv')

num_stations = len(meta)
lats = meta['Latitude'].values
lons = meta['Longitude'].values
station_ids = meta['StationId'].values

# Extract the Learned Matrix from your saved Fusion Model
# We do this by loading the state dictionary you saved in Script 6
print("Extracting Latent Matrix from Fusion Model...")
try:
    state_dict = torch.load('data/fusion_model.pt', map_location='cpu')
    # The learned matrix was saved under the name 'learned_adj'
    raw_learned = state_dict['learned_adj']
    # We must apply softmax across columns just like the forward pass does
    A_learned = F.softmax(raw_learned, dim=1).numpy()
    print("Successfully extracted A_learned from fusion_model.pt")
except FileNotFoundError:
    print("Warning: fusion_model.pt not found. Using a placeholder for A_learned.")
    np.random.seed(42)
    A_learned = F.softmax(torch.rand(num_stations, num_stations), dim=1).numpy()

# ==========================================
# FIGURE 1: DELHI SENSOR NETWORK MAP
# ==========================================
print("Generating Figure 1: Spatial Network Map...")
fig, ax = plt.subplots(figsize=(10, 8))

# Create a graph object
G = nx.Graph()

# Add nodes with their GPS coordinates
for i in range(num_stations):
    G.add_node(i, pos=(lons[i], lats[i]))

# Add edges based on physical distance (only drawing the strongest 15% of connections to avoid clutter)
threshold = np.percentile(A_dist[A_dist > 0], 85)
for i in range(num_stations):
    for j in range(num_stations):
        if i != j and A_dist[i, j] > threshold:
            G.add_edge(i, j, weight=A_dist[i, j])

pos = nx.get_node_attributes(G, 'pos')

# Draw the Map
nx.draw_networkx_nodes(G, pos, node_size=150, node_color='#3498db', edgecolors='black', ax=ax)
nx.draw_networkx_edges(G, pos, alpha=0.3, edge_color='gray', ax=ax)

# Styling
ax.set_title("Delhi Sensor Network: Geographic Topology ($A_{dist}$)", fontsize=14, fontweight='bold')
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.grid(True, linestyle='--', alpha=0.6)
ax.tick_params(left=True, bottom=True, labelleft=True, labelbottom=True)

plt.tight_layout()
plt.savefig('data/fig1_delhi_sensor_map.png', dpi=300)
print("--> Saved: data/fig1_delhi_sensor_map.png")

# ==========================================
# FIGURE 2: ADJACENCY MATRIX HEATMAPS
# ==========================================
print("Generating Figure 2: Adjacency Heatmaps...")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Common styling arguments for seaborn
heatmap_kwargs = {
    'cmap': 'viridis',
    'cbar': True,
    'xticklabels': False,
    'yticklabels': False
}

# 1. Geographic Matrix
sns.heatmap(A_dist, ax=axes[0], **heatmap_kwargs)
axes[0].set_title("Spatial Priors ($A_{dist}$)\nSymmetric & Distance-Decayed", fontweight='bold')
axes[0].set_xlabel("Receiving Node")
axes[0].set_ylabel("Source Node")

# 2. Wind Physics Matrix
sns.heatmap(A_wind, ax=axes[1], **heatmap_kwargs)
axes[1].set_title("Physical Transport ($A_{wind}$)\nAsymmetric & Meteorological", fontweight='bold')
axes[1].set_xlabel("Receiving Node")

# 3. Learned Latent Matrix
sns.heatmap(A_learned, ax=axes[2], **heatmap_kwargs)
axes[2].set_title("Latent AI Graph ($A_{learned}$)\nDense, Correlative & Unconstrained", fontweight='bold')
axes[2].set_xlabel("Receiving Node")

plt.tight_layout()
plt.savefig('data/fig2_adjacency_heatmaps.png', dpi=300)
print("--> Saved: data/fig2_adjacency_heatmaps.png")

print("--- VISUALIZATION SCRIPT COMPLETE ---")