import os
import numpy as np

input_dir = "final_window_ready"
output_dir = "final_window_ready_zscore"
os.makedirs(output_dir, exist_ok=True)

# Indices in the 20-dim feature vector
ENTROPY_IDX = 14
TRATIO_IDX = 15

for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith("_windows.npz"):
        continue

    fpath = os.path.join(input_dir, fname)
    data = np.load(fpath, allow_pickle=True)

    windows = data["windows"]  # (N, 1024, 20)
    feat_names = data["feature_names"]

    entropy = windows[:, :, ENTROPY_IDX]
    tratio = windows[:, :, TRATIO_IDX]

    # Z-score normalization
    entropy_mean, entropy_std = np.mean(entropy), np.std(entropy)
    tratio_mean, tratio_std = np.mean(tratio), np.std(tratio)

    windows[:, :, ENTROPY_IDX] = (entropy - entropy_mean) / (entropy_std + 1e-8)
    windows[:, :, TRATIO_IDX] = (tratio - tratio_mean) / (tratio_std + 1e-8)

    # Save new file
    outpath = os.path.join(output_dir, fname)
    np.savez_compressed(
        outpath,
        windows=windows,
        window_start_indices=data["window_start_indices"],
        original_time=data["original_time"],
        window_size=data["window_size"],
        stride=data["stride"],
        n_windows=data["n_windows"],
        total_timesteps=data["total_timesteps"],
        feature_names=feat_names
    )

    print(f"✅ Normalized {fname} — entropy μ={entropy_mean:.2f}, tratio μ={tratio_mean:.2f}")

print("\n🎯 Z-score normalization complete for entropy and Tratio.")
