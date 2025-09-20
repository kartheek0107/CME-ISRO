import numpy as np
from pathlib import Path

def inspect_fixed_file(npz_file):
    data = np.load(npz_file, allow_pickle=True)
    print(f"\n📂 Inspecting: {npz_file.name}")
    print("=" * 60)

    time_blk = data.get("time_blk", [])
    time_th1 = data.get("time_th1", [])
    time_th2 = data.get("time_th2", [])

    print(f"🕓 Time lengths: BLK={len(time_blk)}, TH1={len(time_th1)}, TH2={len(time_th2)}")

    for var in sorted(data.files):
        if var.startswith(("blk_", "th1_", "th2_")) and not var.endswith("_mask"):
            shape = data[var].shape
            mask_name = f"{var}_mask"
            mask_shape = data[mask_name].shape if mask_name in data else "-"
            print(f"{var:35} | shape: {shape} | mask: {mask_shape}")

def scan_folder(folder):
    folder = Path(folder)
    files = sorted(folder.glob("*_interp_fixed.npz"))
    print(f"🔍 Found {len(files)} files in: {folder.name}")

    for f in files[:3]:  # just show 3 for now
        inspect_fixed_file(f)


if __name__ == "__main__":
    scan_folder("interpFixedD")
