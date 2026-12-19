import numpy as np

# Load the saved data
actuals = np.load('data/actuals.npy')
preds_dist = np.load('data/preds_distance.npy')
preds_wind = np.load('data/preds_wind.npy')

# Calculate RMSE for both
rmse_dist = np.sqrt(np.mean((preds_dist - actuals)**2))
rmse_wind = np.sqrt(np.mean((preds_wind - actuals)**2))

print("="*30)
print(f"Distance Model RMSE: {rmse_dist:.2f}")
print(f"Wind Model RMSE:     {rmse_wind:.2f}")
print("="*30)

if rmse_wind < rmse_dist:
    print(f"SUCCESS: Wind model improved accuracy by {rmse_dist - rmse_wind:.2f} units!")
else:
    print("NOTE: Wind model is similar or slightly higher. We may need to tune the wind graph threshold.")