import numpy as np
import pandas as pd
import xarray as xr
from math import radians, cos, sin, atan2, degrees

print("--- BUILDING PHYSICS (WIND) GRAPH ---")

# 1. Load Station Metadata
meta = pd.read_csv('data/final_station_metadata.csv')
num_stations = len(meta)
lats = meta['Latitude'].values
lons = meta['Longitude'].values

# 2. Load Wind Data
print("Loading ERA5 Wind Data...")
try:
    ds = xr.open_dataset('data/delhi_wind_2020.nc')
    u_wind = ds['u10'].values  # East-West wind
    v_wind = ds['v10'].values  # North-South wind
except FileNotFoundError:
    print("[ERROR] Could not find 'data/delhi_wind_2020.nc'. Please download it from Copernicus.")
    exit()

def calculate_bearing(lat1, lon1, lat2, lon2):
    """Calculates the compass bearing from Station 1 to Station 2"""
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = sin(dlon) * cos(lat2)
    y = cos(lat1) * sin(lat2) - (sin(lat1) * cos(lat2) * cos(dlon))
    initial_bearing = atan2(x, y)
    bearing = (degrees(initial_bearing) + 360) % 360
    return bearing

# 3. Calculate Global Wind Direction Frequencies for Delhi 2020
print("Analyzing 2020 Wind Patterns...")
wind_directions = (np.degrees(np.arctan2(u_wind, v_wind)) + 360) % 360
# Flatten to get all hourly wind readings across the grid
wind_directions_flat = wind_directions.flatten()
wind_directions_flat = wind_directions_flat[~np.isnan(wind_directions_flat)]

# 4. Build the Directed Adjacency Matrix
print("Constructing Directed Graph based on Wind Vectors...")
A_wind = np.zeros((num_stations, num_stations))
tolerance = 30.0 # +/- 30 degrees cone of influence

for i in range(num_stations):
    for j in range(num_stations):
        if i == j:
            A_wind[i, j] = 0.0
            continue
            
        # 1. Get physical bearing from i to j
        bearing = calculate_bearing(lats[i], lons[i], lats[j], lons[j])
        
        # 2. Calculate how often the wind blew in this exact direction
        # Handle the 360 degree wrap-around
        lower_bound = (bearing - tolerance) % 360
        upper_bound = (bearing + tolerance) % 360
        
        if lower_bound < upper_bound:
            match_mask = (wind_directions_flat >= lower_bound) & (wind_directions_flat <= upper_bound)
        else:
            match_mask = (wind_directions_flat >= lower_bound) | (wind_directions_flat <= upper_bound)
            
        frequency = np.sum(match_mask) / len(wind_directions_flat)
        
        # 3. Assign weight (stronger frequency = stronger edge)
        A_wind[i, j] = frequency

# Normalize the matrix so weights are between 0 and 1
A_wind = A_wind / np.max(A_wind)

# Remove very weak connections (noise)
A_wind[A_wind < 0.1] = 0.0

np.save('data/A_wind.npy', A_wind)
print(f"--> Saved A_wind.npy | Shape: {A_wind.shape}")
print("--- WIND GRAPH COMPLETE ---")