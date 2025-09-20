import numpy as np
from pathlib import Path

def inspect_final_npz(directory):
    directory = Path(directory)
    npz_files = list(directory.glob("*.npz"))

    if not npz_files:
        print(f"❌ No .npz files found in {directory}")
        return

    print(f"📁 Found {len(npz_files)} files in: {directory}\n")

    for file in sorted(npz_files):
        print(f"🔍 {file.name}")
        with np.load(file, allow_pickle=True) as data:
            print(f"  → Variables: {sorted(data.files)}")
            print(f"  → Shapes:")
            for key in sorted(data.files):
                print(f"     - {key:30s} : {data[key].shape}")
        print("-" * 60)

# === RUN HERE ===
if __name__ == "__main__":
    inspect_final_npz("final_normalized_Z")  # <-- Update this if your directory is named differently