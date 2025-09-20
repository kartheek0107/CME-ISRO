import numpy as np
import os
from pathlib import Path
from datetime import datetime


def inspect_npz_files(cleaned_dir):
    """Inspect the structure and contents of cleaned NPZ files"""

    cleaned_dir = Path(cleaned_dir)
    npz_files = list(cleaned_dir.glob("*_swis_clean.npz"))

    if not npz_files:
        print("❌ No NPZ files found in the cleaned directory!")
        return

    print(f"Found {len(npz_files)} NPZ files:")
    for f in npz_files:
        print(f"  - {f.name}")

    # Inspect the first file in detail
    first_file = npz_files[0]
    print(f"\n📁 Detailed inspection of: {first_file.name}")
    print("=" * 50)

    with np.load(first_file, allow_pickle=True) as data:
        print(f"Number of arrays: {len(data.files)}")
        print(f"Array names: {sorted(data.files)}")

        print("\n📊 Data summary:")
        print("-" * 30)

        for key in sorted(data.files):
            arr = data[key]
            if key.startswith('time_'):
                # Handle time arrays specially
                print(f"{key:25} | {str(arr.shape):15} | {arr.dtype}")
                if len(arr) > 0:
                    print(f"{'':27} | Time range: {arr[0]} to {arr[-1]}")
            else:
                print(f"{key:25} | {str(arr.shape):15} | {arr.dtype}")
                if arr.size > 0:
                    # Handle NaN values and fill values better
                    valid_mask = np.isfinite(arr) & (arr > -1e30)  # Remove NaN and fill values
                    if np.any(valid_mask):
                        valid_data = arr[valid_mask]
                        print(f"{'':27} | Range: {valid_data.min():.3e} to {valid_data.max():.3e}")
                        print(
                            f"{'':27} | Valid: {np.sum(valid_mask)}/{arr.size} ({100 * np.sum(valid_mask) / arr.size:.1f}%)")
                    else:
                        print(f"{'':27} | No valid data (all NaN/fill values)")

        print(f"\n📈 Quick stats for {first_file.name}:")
        print("-" * 30)

        # Check time coverage
        for time_key in ['time_th1', 'time_th2', 'time_blk']:
            if time_key in data.files:
                times = data[time_key]
                if len(times) > 0:
                    duration = times[-1] - times[0]
                    print(f"{time_key}: {len(times)} points, {duration}")

        # Check data availability
        print(f"\n📋 Data variables present:")
        th1_vars = [k for k in data.files if k.startswith('th1_')]
        th2_vars = [k for k in data.files if k.startswith('th2_')]
        blk_vars = [k for k in data.files if k.startswith('blk_')]

        print(f"  TH1 variables: {len(th1_vars)} - {th1_vars}")
        print(f"  TH2 variables: {len(th2_vars)} - {th2_vars}")
        print(f"  BLK variables: {len(blk_vars)} - {blk_vars}")


def quick_data_check(cleaned_dir):
    """Quick check of data quality across all files"""

    cleaned_dir = Path(cleaned_dir)
    npz_files = list(cleaned_dir.glob("*_swis_clean.npz"))

    print(f"\n🔍 Quick data quality check across {len(npz_files)} files:")
    print("=" * 60)

    for npz_file in sorted(npz_files):
        with np.load(npz_file, allow_pickle=True) as data:
            # Extract date from filename
            date_str = npz_file.name.split('_')[0]

            # Count data points
            th1_points = len(data['time_th1']) if 'time_th1' in data.files else 0
            th2_points = len(data['time_th2']) if 'time_th2' in data.files else 0
            blk_points = len(data['time_blk']) if 'time_blk' in data.files else 0

            print(f"{date_str}: TH1={th1_points:4d}, TH2={th2_points:4d}, BLK={blk_points:4d}")


# === RUN HERE ===
if __name__ == "__main__":
    cleaned_dir = "cleanD"  # <-- Update this path

    inspect_npz_files(cleaned_dir)
    quick_data_check(cleaned_dir)