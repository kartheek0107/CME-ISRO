import numpy as np
import os
from pathlib import Path

# === SETTINGS ===
input_dir = Path("final_combined")  # Directory with final .npz files
output_dir = Path("final_normalized")  # Directory to save normalized files
output_dir.mkdir(exist_ok=True)

# Small epsilon to avoid log(0)
EPSILON = 1e-12


# Log transformation function
def log_normalize(arr):
    arr = np.array(arr, dtype=np.float64)
    arr[arr < 0] = 0  # Ensure non-negativity
    return np.log1p(arr + EPSILON)


# === Normalize batch ===
for file in sorted(input_dir.glob("*.npz")):
    data = np.load(file, allow_pickle=True)
    output = {}

    for key in data.files:
        arr = data[key]
        if key.startswith('time_') or key.endswith('_mask'):
            output[key] = arr  # Skip normalization for time/mask arrays
        elif arr.ndim >= 1 and np.issubdtype(arr.dtype, np.number):
            output[key] = log_normalize(arr)
        else:
            output[key] = arr  # Copy other arrays as-is

    out_path = output_dir / file.name.replace(".npz", "_norm.npz")
    np.savez_compressed(out_path, **output)
    print(f"✅ Normalized: {out_path.name}")
