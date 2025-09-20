import os
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from spacepy import pycdf

# Vars to keep
TH_VARS = [
    'integrated_flux_mod',
    'integrated_flux_s9_mod','integrated_flux_s10_mod','integrated_flux_s11_mod',
    'integrated_flux_s15_mod', 'integrated_flux_s16_mod',
    'integrated_flux_s17_mod', 'integrated_flux_s18_mod', 'integrated_flux_s19_mod'
]
BLK_VARS = [
    'proton_density', 'proton_bulk_speed', 'proton_thermal', 'alpha_density'
]
EPOCH_VAR = 'epoch_for_cdf_mod'


def convert_epoch_to_datetime(epoch):
    """Convert CDF epoch to datetime objects - robust version"""
    # First, let's examine what type of epoch we're dealing with
    epoch_array = np.array(epoch)

    # Check if epochs are already datetime objects
    if len(epoch_array) > 0 and hasattr(epoch_array[0], 'year'):
        return epoch_array

    try:
        # Try SpacePy's built-in conversion methods
        from spacepy.pycdf import lib

        # Check if it's TT2000 format
        if hasattr(lib, 'tt2000_to_datetime'):
            return np.array([lib.tt2000_to_datetime(e) for e in epoch])

        # Check if it's CDF_EPOCH format (milliseconds since 1-Jan-0000)
        elif hasattr(lib, 'epoch_to_datetime'):
            return np.array([lib.epoch_to_datetime(e) for e in epoch])

    except Exception as e1:
        print(f"SpacePy conversion failed: {e1}")

    try:
        # Fallback: Try to determine epoch type by examining values
        first_val = float(epoch[0])

        # If values are very large (> 1e15), likely TT2000 nanoseconds since 2000-01-01
        if first_val > 1e15:
            # Convert TT2000 nanoseconds to datetime
            # TT2000 epoch is 2000-01-01 12:00:00 UTC
            tt2000_epoch = datetime(2000, 1, 1, 12, 0, 0)
            return np.array([tt2000_epoch + timedelta(microseconds=e / 1000) for e in epoch])

        # If values are moderate (1e12 to 1e15), likely milliseconds since Unix epoch
        elif first_val > 1e12:
            return np.array([datetime.utcfromtimestamp(e / 1000.0) for e in epoch])

        # If values are smaller, likely seconds since Unix epoch
        else:
            return np.array([datetime.utcfromtimestamp(e) for e in epoch])

    except Exception as e2:
        print(f"Fallback conversion failed: {e2}")
        # Last resort: return the original epoch values
        return epoch_array


def extract_vars(cdf_path, keep_vars):
    """Extract specified variables from CDF file"""
    with pycdf.CDF(str(cdf_path)) as f:
        out = {var: f[var][...] for var in keep_vars if var in f}
        if EPOCH_VAR in f:
            out[EPOCH_VAR] = convert_epoch_to_datetime(f[EPOCH_VAR][...])
    return out


def process_swis_day(th1_path, th2_path, blk_path, output_dir):
    """Process one day of SWIS data"""
    th1 = extract_vars(th1_path, TH_VARS)
    th2 = extract_vars(th2_path, TH_VARS)
    blk = extract_vars(blk_path, BLK_VARS)

    date_str = Path(th1_path).name.split("_")[4]  # Get '20250630' from filename
    save_path = os.path.join(output_dir, f"{date_str}_swis_clean.npz")

    np.savez_compressed(
        save_path,
        time_th1=th1[EPOCH_VAR], **{f"th1_{k}": v for k, v in th1.items() if k != EPOCH_VAR},
        time_th2=th2[EPOCH_VAR], **{f"th2_{k}": v for k, v in th2.items() if k != EPOCH_VAR},
        time_blk=blk[EPOCH_VAR], **{f"blk_{k}": v for k, v in blk.items() if k != EPOCH_VAR},
    )
    print(f"✅ Saved: {save_path}")


def batch_process(input_dir, output_dir):
    """Process all CDF files in the input directory"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    cdf_files = list(input_dir.glob("*.cdf"))
    if not cdf_files:
        print("❌ No .cdf files found in input directory!")
        return

    # Group files by date
    grouped = {}
    for f in cdf_files:
        parts = f.name.split("_")
        if len(parts) < 6:
            continue
        date_str = parts[4]  # '20250630'
        grouped.setdefault(date_str, []).append(f)

    print(f"Found {len(grouped)} unique days.")

    for date, files in grouped.items():
        th1 = th2 = blk = None
        for f in files:
            if "_TH1_" in f.name:
                th1 = f
            elif "_TH2_" in f.name:
                th2 = f
            elif "_BLK_" in f.name:
                blk = f

        if not th1 or not th2 or not blk:
            print(f"⚠️ Skipping {date}: Missing file(s)")
            print(f"  TH1: {'FOUND' if th1 else 'MISSING'}")
            print(f"  TH2: {'FOUND' if th2 else 'MISSING'}")
            print(f"  BLK: {'FOUND' if blk else 'MISSING'}")
            continue

        try:
            process_swis_day(th1, th2, blk, output_dir)
        except Exception as e:
            print(f"❌ Error processing {date}: {e}")


# === RUN HERE ===
if __name__ == "__main__":
    input_dir = "DATA"  # <-- Set this
    output_dir = "cleanD"  # <-- Set this
    batch_process(input_dir, output_dir)