import numpy as np
from scipy.interpolate import PchipInterpolator
from spacepy import pycdf
from pathlib import Path

# === CONFIG ===
DATA_DIR = Path("DATA")               # Directory with CDF files
OUT_DIR = Path("aligned_blk")         # Output directory for aligned NPZs
OUT_DIR.mkdir(exist_ok=True)
VARIABLES = ['proton_density', 'proton_bulk_speed', 'proton_thermal', 'alpha_density']
FILL_VALUE = -1e31

def unix_times(cdf_time):
    return np.array([t.timestamp() for t in cdf_time], dtype=np.float64)

def align_blk_to_th1(blk_path, th1_path, out_path):
    try:
        blk = pycdf.CDF(str(blk_path))
        th1 = pycdf.CDF(str(th1_path))

        t_blk_unix = unix_times(blk['epoch_for_cdf_mod'][...])
        t_th1 = th1['epoch_for_cdf_mod'][...]
        t_th1_unix = unix_times(t_th1)

        result = {'time_th1': t_th1}

        for var in VARIABLES:
            data = np.array(blk[var][...], dtype=np.float64)
            data[data == FILL_VALUE] = np.nan
            valid = ~np.isnan(data)

            if np.count_nonzero(valid) < 2:
                interp = np.full_like(t_th1_unix, np.nan)
            else:
                interp = PchipInterpolator(t_blk_unix[valid], data[valid], extrapolate=False)(t_th1_unix)

            result[f"blk_{var}"] = interp
            result[f"blk_{var}_mask"] = np.isnan(interp)

        np.savez_compressed(out_path, **result)
        print(f"✅ Saved: {out_path.name}")

    except Exception as e:
        print(f"❌ Failed on {blk_path.name}: {e}")

def batch_process():
    blk_files = sorted(DATA_DIR.glob("*_BLK_*.cdf"))
    th1_files = sorted(DATA_DIR.glob("*_TH1_*.cdf"))

    th1_map = {f.name.split("_")[4]: f for f in th1_files}

    for blk_file in blk_files:
        date = blk_file.name.split("_")[4]
        if date not in th1_map:
            print(f"⚠️ Skipping {date}: TH1 file missing")
            continue

        out_path = OUT_DIR / f"{date}_blk_aligned.npz"
        align_blk_to_th1(blk_file, th1_map[date], out_path)

if __name__ == "__main__":
    batch_process()
