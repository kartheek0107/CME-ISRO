import numpy as np
from spacepy import pycdf
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime


def debug_conversion_issues(date_str, data_dir, npz_dir):
    """
    Debug the specific issues found in data conversion
    """
    print(f"🔍 Debugging conversion issues for {date_str}")
    print("=" * 80)

    data_dir = Path(data_dir)
    npz_dir = Path(npz_dir)

    # Find files
    th1_file = None
    th2_file = None
    blk_file = None

    for cdf_file in data_dir.glob("*.cdf"):
        if date_str in cdf_file.name:
            if "_TH1_" in cdf_file.name:
                th1_file = cdf_file
            elif "_TH2_" in cdf_file.name:
                th2_file = cdf_file
            elif "_BLK_" in cdf_file.name:
                blk_file = cdf_file

    # Load NPZ
    npz_file = npz_dir / f"{date_str}_interp_fixed.npz"
    npz_data = np.load(npz_file, allow_pickle=True)

    print("📋 NPZ file contents:")
    for key in npz_data.keys():
        data = npz_data[key]
        print(f"  {key:30} | {data.shape} | {data.dtype}")

    print("\n" + "=" * 80)

    # 1. Investigate TH1 time mismatch
    print("🔍 TH1 Time Investigation:")
    if th1_file:
        with pycdf.CDF(str(th1_file)) as cdf:
            th1_time = cdf['epoch_for_cdf_mod'][...]
            th1_flux = cdf['integrated_flux_mod'][...]

            print(f"TH1 original time points: {len(th1_time)}")
            print(f"TH1 original flux shape: {th1_flux.shape}")
            print(f"TH1 first time: {th1_time[0]}")
            print(f"TH1 last time: {th1_time[-1]}")
            print(f"TH1 time step: {th1_time[1] - th1_time[0]} seconds")

            # Check if there's a time array in NPZ
            if 'time' in npz_data:
                npz_time = npz_data['time']
                print(f"NPZ time points: {len(npz_time)}")
                print(f"NPZ first time: {npz_time[0]}")
                print(f"NPZ last time: {npz_time[-1]}")

                # Check which time point is missing
                if len(th1_time) > len(npz_time):
                    print(f"❗ Missing the last time point: {th1_time[-1]}")
                    print(f"❗ Time difference: {th1_time[-1] - npz_time[-1]} seconds")

            # Check fill values in original TH1
            valid_mask = np.isfinite(th1_flux)
            print(f"TH1 valid data points: {valid_mask.sum()}/{th1_flux.size}")
            print(f"TH1 fill/NaN percentage: {(1 - valid_mask.sum() / th1_flux.size) * 100:.1f}%")

    print("\n" + "-" * 40)

    # 2. Investigate BLK data issues
    print("🌊 BLK Data Investigation:")
    if blk_file:
        with pycdf.CDF(str(blk_file)) as cdf:
            blk_time = cdf['epoch_for_cdf_mod'][...]
            blk_density = cdf['proton_density'][...]

            print(f"BLK original time points: {len(blk_time)}")
            print(f"BLK original density shape: {blk_density.shape}")
            print(f"BLK first time: {blk_time[0]}")
            print(f"BLK last time: {blk_time[-1]}")
            print(f"BLK time step: {blk_time[1] - blk_time[0]} seconds")

            # Check fill values
            fill_mask = blk_density < -1e30
            valid_mask = blk_density >= -1e30
            print(f"BLK fill values: {fill_mask.sum()}/{len(blk_density)}")
            print(f"BLK valid data: {valid_mask.sum()}/{len(blk_density)}")
            print(f"BLK fill percentage: {fill_mask.sum() / len(blk_density) * 100:.1f}%")

            # Show some sample values
            print(f"BLK first 10 values: {blk_density[:10]}")
            print(f"BLK last 10 values: {blk_density[-10:]}")

            # Check NPZ BLK data
            npz_blk_density = npz_data['blk_proton_density']
            print(f"NPZ BLK density shape: {npz_blk_density.shape}")
            print(f"NPZ BLK first 5 values: {npz_blk_density[:5].flatten()}")
            print(f"NPZ BLK last 5 values: {npz_blk_density[-5:].flatten()}")

            # Check if NPZ BLK has time info
            if 'blk_time' in npz_data:
                npz_blk_time = npz_data['blk_time']
                print(f"NPZ BLK time points: {len(npz_blk_time)}")
                print(f"NPZ BLK first time: {npz_blk_time[0]}")
                print(f"NPZ BLK last time: {npz_blk_time[-1]}")

    print("\n" + "-" * 40)

    # 3. Compare time grids
    print("⏰ Time Grid Comparison:")
    time_info = {}

    # Original time grids
    if th1_file:
        with pycdf.CDF(str(th1_file)) as cdf:
            time_info['TH1_original'] = cdf['epoch_for_cdf_mod'][...]

    if th2_file:
        with pycdf.CDF(str(th2_file)) as cdf:
            time_info['TH2_original'] = cdf['epoch_for_cdf_mod'][...]

    if blk_file:
        with pycdf.CDF(str(blk_file)) as cdf:
            time_info['BLK_original'] = cdf['epoch_for_cdf_mod'][...]

    # NPZ time grids
    if 'time' in npz_data:
        time_info['NPZ_main'] = npz_data['time']

    if 'blk_time' in npz_data:
        time_info['NPZ_blk'] = npz_data['blk_time']

    # Compare all time grids
    for name, time_array in time_info.items():
        print(f"{name:15} | {len(time_array):6} points | {time_array[0]:12.0f} to {time_array[-1]:12.0f}")

    # Check time alignment
    print("\n📊 Time Alignment Check:")
    if 'TH1_original' in time_info and 'NPZ_main' in time_info:
        th1_time = time_info['TH1_original']
        npz_time = time_info['NPZ_main']

        # Check if times are aligned
        common_len = min(len(th1_time), len(npz_time))
        time_diff = th1_time[:common_len] - npz_time[:common_len]
        max_time_diff = np.max(np.abs(time_diff))

        print(f"TH1 vs NPZ time alignment: Max difference = {max_time_diff:.6f} seconds")

        if max_time_diff > 1.0:  # More than 1 second difference
            print("❌ Time grids are NOT aligned!")
        else:
            print("✅ Time grids are well aligned")

    print("\n" + "=" * 80)

    # 4. Recommendations
    print("💡 RECOMMENDATIONS:")
    print("1. BLK Data Issue: Your BLK data is severely truncated (8,344 vs 17,275 points)")
    print("   - Check your interpolation/resampling code for BLK data")
    print("   - Verify the time grid used for BLK interpolation")
    print("   - Consider if you need to match BLK time grid to TH1/TH2")

    print("\n2. TH1 Missing Time Point:")
    print("   - One time point is missing from TH1 (likely the last one)")
    print("   - Check if this is intentional or a bug in your conversion")

    print("\n3. Fill Value Handling:")
    print("   - Original data has many fill values (-1e31 for BLK, NaN for TH1/TH2)")
    print("   - NPZ data has interpolated values replacing fill values")
    print("   - Verify if this interpolation is appropriate for your analysis")

    print("\n4. Data Validation:")
    print("   - The small numerical differences (1e-9 to 1e-14) are excellent")
    print("   - Main concerns are time grid consistency and fill value handling")


def plot_time_coverage(date_str, data_dir, npz_dir):
    """
    Plot time coverage to visualize the issues
    """
    print(f"\n📈 Creating time coverage plot for {date_str}")

    data_dir = Path(data_dir)
    npz_dir = Path(npz_dir)

    # Find files
    th1_file = th2_file = blk_file = None
    for cdf_file in data_dir.glob("*.cdf"):
        if date_str in cdf_file.name:
            if "_TH1_" in cdf_file.name:
                th1_file = cdf_file
            elif "_TH2_" in cdf_file.name:
                th2_file = cdf_file
            elif "_BLK_" in cdf_file.name:
                blk_file = cdf_file

    # Load NPZ
    npz_file = npz_dir / f"{date_str}_interp.npz"
    npz_data = np.load(npz_file, allow_pickle=True)

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 6))

    y_pos = 0
    labels = []

    # Plot original data time coverage
    if th1_file:
        with pycdf.CDF(str(th1_file)) as cdf:
            th1_time = cdf['epoch_for_cdf_mod'][...]
            ax.plot(th1_time, [y_pos] * len(th1_time), 'b.', markersize=0.5, label='TH1 Original')
            labels.append('TH1 Original')
            y_pos += 1

    if th2_file:
        with pycdf.CDF(str(th2_file)) as cdf:
            th2_time = cdf['epoch_for_cdf_mod'][...]
            ax.plot(th2_time, [y_pos] * len(th2_time), 'g.', markersize=0.5, label='TH2 Original')
            labels.append('TH2 Original')
            y_pos += 1

    if blk_file:
        with pycdf.CDF(str(blk_file)) as cdf:
            blk_time = cdf['epoch_for_cdf_mod'][...]
            ax.plot(blk_time, [y_pos] * len(blk_time), 'r.', markersize=0.5, label='BLK Original')
            labels.append('BLK Original')
            y_pos += 1

    # Plot NPZ data time coverage
    if 'time' in npz_data:
        npz_time = npz_data['time']
        ax.plot(npz_time, [y_pos] * len(npz_time), 'b^', markersize=0.8, label='NPZ Main')
        labels.append('NPZ Main')
        y_pos += 1

    if 'blk_time' in npz_data:
        npz_blk_time = npz_data['blk_time']
        ax.plot(npz_blk_time, [y_pos] * len(npz_blk_time), 'r^', markersize=0.8, label='NPZ BLK')
        labels.append('NPZ BLK')
        y_pos += 1

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel('Time (seconds since epoch)')
    ax.set_title(f'Time Coverage Comparison - {date_str}')
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(f'time_coverage_{date_str}.png', dpi=150, bbox_inches='tight')
    plt.show()

    print(f"✅ Time coverage plot saved as 'time_coverage_{date_str}.png'")


def check_fill_value_interpolation(date_str, data_dir, npz_dir):
    """
    Check how fill values were handled during interpolation
    """
    print(f"\n🔍 Checking fill value interpolation for {date_str}")

    data_dir = Path(data_dir)
    npz_dir = Path(npz_dir)

    # Find BLK file
    blk_file = None
    for cdf_file in data_dir.glob("*.cdf"):
        if date_str in cdf_file.name and "_BLK_" in cdf_file.name:
            blk_file = cdf_file
            break

    if not blk_file:
        print("❌ BLK file not found")
        return

    # Load data
    npz_file = npz_dir / f"{date_str}_interp.npz"
    npz_data = np.load(npz_file, allow_pickle=True)

    with pycdf.CDF(str(blk_file)) as cdf:
        blk_density = cdf['proton_density'][...]
        blk_time = cdf['epoch_for_cdf_mod'][...]

        # Find valid data periods
        valid_mask = blk_density >= -1e30
        fill_mask = blk_density < -1e30

        print(f"Original BLK data: {len(blk_density)} points")
        print(f"Valid data: {valid_mask.sum()} points ({valid_mask.sum() / len(blk_density) * 100:.1f}%)")
        print(f"Fill values: {fill_mask.sum()} points ({fill_mask.sum() / len(blk_density) * 100:.1f}%)")

        # Check NPZ data
        npz_blk_density = npz_data['blk_proton_density'].flatten()
        print(f"NPZ BLK data: {len(npz_blk_density)} points")
        print(f"Min value: {np.min(npz_blk_density):.2f}")
        print(f"Max value: {np.max(npz_blk_density):.2f}")
        print(f"Mean value: {np.mean(npz_blk_density):.2f}")

        # Check if NPZ only covers valid data periods
        if len(npz_blk_density) < len(blk_density):
            print(f"❗ NPZ has {len(blk_density) - len(npz_blk_density)} fewer points")
            print("   This suggests interpolation only covered periods with valid data")


# === USAGE ===
if __name__ == "__main__":
    data_dir = "C:/Users/Srinivas/PycharmProjects/PythonProject/DATA"
    npz_dir = "C:/Users/Srinivas/PycharmProjects/PythonProject/interpFixedD"

    debug_conversion_issues("20240801", data_dir, npz_dir)

    # Uncomment to create plots and additional analysis
    # plot_time_coverage("20240801", data_dir, npz_dir)
    # check_fill_value_interpolation("20240801", data_dir, npz_dir)