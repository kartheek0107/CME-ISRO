import numpy as np
from pathlib import Path
from spacepy import pycdf
from scipy.interpolate import PchipInterpolator
from datetime import datetime

def parse_epoch(epoch_array):
    return np.array([ep.datetime() if hasattr(ep, 'datetime') else ep for ep in epoch_array], dtype='datetime64[ms]')

def extract_vars(cdf_path):
    with pycdf.CDF(str(cdf_path)) as f:
        out = {}
        for var in f:
            if var.startswith("integrated_flux") or "epoch" in var:
                out[var] = f[var][:]
        return out

def interpolate_self(time_raw, values):
    time_numeric = time_raw.astype('datetime64[s]').astype(float)

    # Remove duplicates in time (required for PCHIP)
    unique_times, unique_indices = np.unique(time_numeric, return_index=True)

    if values.ndim == 1:
        values = values[unique_indices]
        valid = np.isfinite(values)
        if np.count_nonzero(valid) > 1:
            return np.interp(unique_times, unique_times[valid], values[valid], left=np.nan, right=np.nan)
        else:
            return np.full_like(unique_times, np.nan)
    else:
        values = values[unique_indices, :]
        result = np.full(values.shape, np.nan)
        for i in range(values.shape[1]):
            valid = np.isfinite(values[:, i])
            if np.count_nonzero(valid) > 1:
                try:
                    interp = PchipInterpolator(unique_times[valid], values[valid, i])
                    result[:, i] = interp(unique_times)
                except Exception as e:
                    print(f"⚠️ Interpolation failed at bin {i}: {e}")
        return result

def process_day(cdf_path, output_folder):
    day_str = cdf_path.name.split("_")[4]
    output_file = Path(output_folder) / f"{day_str}_aligned.npz"

    data = extract_vars(cdf_path)
    if 'epoch_for_cdf_mod' not in data:
        print(f"❌ {day_str}: No epoch in CDF.")
        return

    time_th1 = parse_epoch(data['epoch_for_cdf_mod'])

    aligned = {'time_th1': time_th1}
    for var, values in data.items():
        if "epoch" in var:
            continue
        aligned[var] = interpolate_self(time_th1, values)

    np.savez_compressed(output_file, **aligned)
    print(f"✅ Saved: {output_file.name}")

def batch_align_self(input_dir, output_dir):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    cdf_files = sorted(input_dir.glob("*.cdf"))
    if not cdf_files:
        print("❌ No CDF files found in input folder.")
        return

    for f in cdf_files:
        if "_TH1_" in f.name or "_TH2_" in f.name:  # Can limit to only TH1 or TH2
            process_day(f, output_dir)

# ==== RUN ====
if __name__ == "__main__":
    batch_align_self(
        input_dir="DATA",          # Folder with TH1 or TH2 .cdf files
        output_dir="aligned_th1_th2"   # Where to store aligned .npz files
    )
