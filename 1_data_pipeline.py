import pandas as pd
import numpy as np
import os
import time
from math import radians, cos, sin, asin, sqrt
from geopy.geocoders import Nominatim

print("--- STARTING DATA PIPELINE ---")

# 1. Load the Datasets
print("Loading raw CSVs...")
df_raw = pd.read_csv('data/station_hour.csv', low_memory=False)
stations_meta = pd.read_csv('data/stations.csv')

# 2. Filter for Delhi and the Year 2020
print("Filtering for Delhi and Year 2020...")
delhi_meta = stations_meta[stations_meta['City'] == 'Delhi'].copy()
delhi_stations = delhi_meta['StationId'].unique()

df = df_raw[df_raw['StationId'].isin(delhi_stations)].copy()
df['Datetime'] = pd.to_datetime(df['Datetime'])
# 2020 is the most robust year in this specific Kaggle dataset
df = df[(df['Datetime'] >= '2020-01-01') & (df['Datetime'] <= '2020-12-31')]

# 3. Pivot and Clean (Aligning Time and Stations)
print("Aligning Time x Stations Matrix...")
pivot_df = df.pivot(index='Datetime', columns='StationId', values='PM2.5')

# Drop stations missing more than 20% of their data
threshold = len(pivot_df) * 0.8
pivot_df = pivot_df.dropna(axis=1, thresh=threshold)

# Impute the remaining data (Linear interpolation for short gaps, fill for the rest)
pivot_df = pivot_df.interpolate(method='linear', limit=6).bfill().ffill()

# 4. Geocode the Surviving Stations
surviving_station_ids = pivot_df.columns
surviving_meta = delhi_meta[delhi_meta['StationId'].isin(surviving_station_ids)].copy()

print(f"\nFetching GPS Coordinates for {len(surviving_meta)} surviving stations...")
# Nominatim requires a unique user agent
geolocator = Nominatim(user_agent="gnn_delhi_research_v1")

lats = []
lons = []
valid_stations = []

for index, row in surviving_meta.iterrows():
    # Clean string to help the API find it
    search_query = f"{row['StationName']}, Delhi, India".replace(" - DPCC", "").replace(" - IMD", "").replace(" - CPCB", "")
    try:
        location = geolocator.geocode(search_query, timeout=10)
        if location:
            lats.append(location.latitude)
            lons.append(location.longitude)
            valid_stations.append(row['StationId'])
            print(f"[SUCCESS] {search_query} -> ({round(location.latitude, 4)}, {round(location.longitude, 4)})")
        else:
            print(f"[FAILED] Could not locate: {search_query}")
        
        # Sleep to prevent getting banned by the free API
        time.sleep(1.5) 
    except Exception as e:
        print(f"[ERROR] API failed on {search_query}: {e}")
        time.sleep(2)

# 5. Finalize N Dimension (Drop any stations the API couldn't map)
print("\nFinalizing matrix dimensions...")
pivot_df = pivot_df[valid_stations]
num_stations = len(valid_stations)

# ==========================================
# OUTPUT 1: THE FEATURE TENSOR (X)
# ==========================================
X = pivot_df.values
X = np.expand_dims(X, axis=-1) # Shape: (Time, Nodes, 1)
np.save('data/X_tensor.npy', X)
print(f"--> Saved X_tensor.npy | Shape: {X.shape}")

# ==========================================
# OUTPUT 2: THE DISTANCE GRAPH (A_dist)
# ==========================================
def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    a = sin((lat2 - lat1)/2)**2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1)/2)**2
    return 2 * 6371 * asin(sqrt(a)) 

dist_matrix = np.zeros((num_stations, num_stations))
for i in range(num_stations):
    for j in range(num_stations):
        if i != j:
            dist_matrix[i, j] = haversine(lons[i], lats[i], lons[j], lats[j])

# Convert physical distance to an edge weight (Gaussian Kernel)
sigma = 10.0 # 10km threshold
adj_matrix = np.exp(- (dist_matrix ** 2) / (sigma ** 2))
adj_matrix[adj_matrix < 0.1] = 0.0 # Remove negligible connections

np.save('data/A_dist.npy', adj_matrix)
print(f"--> Saved A_dist.npy   | Shape: {adj_matrix.shape}")

# ==========================================
# OUTPUT 3: THE MASTER KEY METADATA
# ==========================================
final_meta = pd.DataFrame({
    'StationId': valid_stations, 
    'Latitude': lats, 
    'Longitude': lons
})
final_meta.to_csv('data/final_station_metadata.csv', index=False)
print(f"--> Saved final_station_metadata.csv | Total Valid Stations (N): {num_stations}")
print("\n--- PIPELINE COMPLETE. READY FOR PYTORCH. ---")