import numpy as np
from pathlib import Path
import os

# === CONFIG ===
input_dir = Path("final_normalized")      # where log-scaled files are
output_dir = Path("final_normalized_Z")   # where z-score files go
output_dir.mkdir(exist_ok=True)

# === FUNCTION ===
def zscore_normalize(arr):
    mean = np.nanmean(arr)
    std = np.nanstd(arr)
    return (arr - mean) / std if std > 0 else arr * 0

# === PROCESS ===
for file in input_dir.glob("*.npz"):
    data = np.load(file, allow_pickle=True)
    out = {}
    for k in data.files:
        arr = data[k]
        # Normalize only data arrays (not time)
        if k.startswith(("th1_", "th2_", "blk_")) and not k.endswith("_mask"):
            out[k] = zscore_normalize(arr)
        else:
            out[k] = arr  # keep masks, time as is

    out_path = output_dir / file.name
    np.savez_compressed(out_path, **out)
    print(f"✅ Normalized: {file.name}")

print("🎯 All files standardized using Z-score.")
