import numpy as np
import os
from pathlib import Path

# === PATHS ===
interp_dir = Path("interpD")
blk_dir = Path("aligned_blk")
output_dir = Path("final_combined")
output_dir.mkdir(exist_ok=True)

# === Batch Process ===
for interp_file in sorted(interp_dir.glob("*.npz")):
    date = interp_file.stem.split("_")[0]  # e.g., 20240507
    blk_file = blk_dir / f"{date}_blk_aligned.npz"
    if not blk_file.exists():
        print(f"❌ Skipping {date} — BLK missing")
        continue

    # Load files
    interp = np.load(interp_file, allow_pickle=True)
    blk = np.load(blk_file, allow_pickle=True)

    # Start merged dict with TH1/TH2 content
    combined = {
        k: interp[k] for k in interp.files
        if k.startswith("th1_") or k.startswith("th2_") or k.startswith("time_th1") or k.startswith("time_th2")
    }

    # Add BLK content
    for k in blk.files:
        if k.startswith("blk_") or k == "time_blk":
            combined[k] = blk[k]

    # Save
    output_path = output_dir / f"{date}_final.npz"
    np.savez_compressed(output_path, **combined)
    print(f"✅ Saved combined file: {output_path.name}")
