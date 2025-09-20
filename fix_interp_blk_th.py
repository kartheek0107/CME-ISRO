import numpy as np
from pathlib import Path
from scipy.interpolate import PchipInterpolator


def reinterp_to_full_grid(arr, mask, full_len):
    """Interpolate a 1D variable to match full time grid"""
    if arr.ndim == 1:
        arr = arr[:, np.newaxis]
    if mask.ndim == 1:
        mask = mask[:, np.newaxis]

    x_full = np.arange(full_len)
    valid = np.where(mask[:, 0])[0]

    if len(valid) < 2:
        return np.zeros((full_len, 1)), np.zeros((full_len, 1), dtype=bool)

    interpolator = PchipInterpolator(valid, arr[valid, 0])
    filled = interpolator(x_full).reshape(-1, 1)
    new_mask = np.zeros((full_len, 1), dtype=bool)
    new_mask[valid] = True
    return filled, new_mask


def fix_file(npz_path, output_dir):
    data = np.load(npz_path, allow_pickle=True)
    out = {}

    # Preserve time arrays
    time_blk = data["time_blk"]
    time_th1 = data["time_th1"]
    time_th2 = data["time_th2"]
    L_blk, L_th1, L_th2 = len(time_blk), len(time_th1), len(time_th2)

    for key in data.files:
        if key.startswith("blk_") and not key.endswith("_mask"):
            arr = data[key]
            mask = data.get(f"{key}_mask", ~np.isnan(arr))
            fixed, fixed_mask = reinterp_to_full_grid(arr, mask, L_blk)
            out[key] = fixed
            out[f"{key}_mask"] = fixed_mask

        elif key.startswith("th1_") and not key.endswith("_mask"):
            arr = data[key]
            if arr.shape[0] != L_th1:
                arr = np.pad(arr, ((0, L_th1 - arr.shape[0]), (0, 0)), mode='edge')
            out[key] = arr
            out[f"{key}_mask"] = data.get(f"{key}_mask", ~np.isnan(arr))

        elif key.startswith("th2_") and not key.endswith("_mask"):
            arr = data[key]
            if arr.shape[0] != L_th2:
                arr = np.pad(arr, ((0, L_th2 - arr.shape[0]), (0, 0)), mode='edge')
            out[key] = arr
            out[f"{key}_mask"] = data.get(f"{key}_mask", ~np.isnan(arr))

        else:
            out[key] = data[key]

    out_path = Path(output_dir) / npz_path.name.replace("_interp.npz", "_interp_fixed.npz")
    np.savez_compressed(out_path, **out)
    print(f"✅ Fixed: {out_path.name}")


def batch_process(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    files = sorted(input_dir.glob("*_interp.npz"))
    for f in files:
        try:
            fix_file(f, output_dir)
        except Exception as e:
            print(f"❌ {f.name}: {e}")

    print("✅ All files patched.")


# === Run here ===
if __name__ == "__main__":
    batch_process("interpD", "interpFixedD")
