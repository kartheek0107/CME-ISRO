import os
import numpy as np

input_dir = "final_window_ready"
output_dir = "final_window_lognorm"
os.makedirs(output_dir, exist_ok=True)

# Constants
LOG_EPSILON = 1e-8  # for log stability
DERIVED_INDICES = [14, 15, 16]  # entropy, tratio, speed_range

for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith("_windows.npz"):
        continue

    try:
        data = np.load(os.path.join(input_dir, fname), allow_pickle=True)
        windows = data["windows"].copy()  # shape: (N, 1024, 20)
        feature_names = data["feature_names"]

        # Sanity check
        assert windows.shape[2] == len(feature_names) == 20, "Unexpected feature count"

        # Log normalize only derived parameters
        for idx in DERIVED_INDICES:
            feat = windows[:, :, idx]
            windows[:, :, idx] = np.log(feat + LOG_EPSILON)

        # Save output
        out_name = fname.replace("_windows.npz", "_win_lognorm.npz")
        np.savez_compressed(
            os.path.join(output_dir, out_name),
            windows=windows,
            window_start_indices=data["window_start_indices"],
            original_time=data["original_time"],
            window_size=data["window_size"],
            stride=data["stride"],
            n_windows=data["n_windows"],
            total_timesteps=data["total_timesteps"],
            feature_names=feature_names,
            lognorm_indices=DERIVED_INDICES,
            lognorm_eps=LOG_EPSILON
        )

        print(f"✅ Saved (log-normalized derived features): {out_name}")

    except Exception as e:
        print(f"❌ Failed {fname} — {e}")
