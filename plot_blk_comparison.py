import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import timedelta

def plot_filled_vs_interp(date_str, var="blk_proton_density", hours_window=4):
    filled_file = Path("filledD") / f"{date_str}_filled.npz"
    interp_file = Path("interpD") / f"{date_str}_interp.npz"

    if not filled_file.exists() or not interp_file.exists():
        print(f"❌ Missing one of: {filled_file.name}, {interp_file.name}")
        return

    filled = np.load(filled_file, allow_pickle=True)
    interp = np.load(interp_file, allow_pickle=True)

    time = filled["time_blk"]
    var_filled = filled[var].squeeze()
    var_interp = interp[var].squeeze()

    if len(var_filled) != len(time):
        print(f"⚠️ Shape mismatch in filled: {len(var_filled)} vs {len(time)}")
    if len(var_interp) != len(time):
        print(f"⚠️ Shape mismatch in interp: {len(var_interp)} vs {len(time)}")

    # Time slicing
    start_idx = 1000  # adjust as needed
    end_idx = start_idx + int(hours_window * 3600 // 5)  # 5s cadence

    t_slice = time[start_idx:end_idx]
    f_slice = var_filled[start_idx:end_idx]
    i_slice = var_interp[start_idx:end_idx]

    plt.figure(figsize=(14, 5))
    plt.title(f"{var} — Filled vs Interpolated — {date_str} (Zoomed)", fontsize=15)
    plt.plot(t_slice, f_slice, label="Filled", linestyle="--", color="blue")
    plt.plot(t_slice, i_slice, label="Interpolated", linestyle="-", color="pink", alpha=0.8)
    plt.ylabel("Value")
    plt.xlabel("Time")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_filled_vs_interp("20241107", var="th1_integrated_flux_s9_mod", hours_window=3)
