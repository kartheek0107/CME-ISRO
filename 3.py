import numpy as np
import matplotlib.pyplot as plt

# ==== CONFIG ====
var = "th1_integrated_flux_mod"
i_bin = 11  # Sector index

filled_path = "filledD/20240801_filled.npz"
interp_path = "aligned_th1_th2/20240801_aligned.npz"

# ==== LOAD ====
filled = np.load(filled_path, allow_pickle=True)
interp = np.load(interp_path, allow_pickle=True)

# ==== LENGTH CHECK ====
filled_len = min(len(filled['time_th1']), filled[var].shape[0])
interp_len = min(len(interp['time_th1']), interp[var].shape[0])

# ==== PLOT SIDE BY SIDE ====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# Filled plot
ax1.plot(filled['time_th1'][:filled_len], filled[var][:filled_len, i_bin],
         color='crimson', linewidth=1.5, alpha=0.8)
ax1.set_title(f"ORIGINAL: {var} (Bin {i_bin})", fontsize=15, color='darkred')
ax1.grid(True, alpha=0.3)
ax1.set_xlabel("Time")
ax1.set_ylabel("Flux")

# Stats
orig_data = filled[var][:filled_len, i_bin]
stats = f"""Points: {len(orig_data)}
Mean: {np.nanmean(orig_data):.3e}
Std: {np.nanstd(orig_data):.3e}
NaNs: {np.isnan(orig_data).sum()}"""
ax1.text(0.02, 0.98, stats, transform=ax1.transAxes, va='top',
         bbox=dict(boxstyle="round", facecolor='mistyrose', alpha=0.8), fontsize=9)

# Interp plot
ax2.plot(interp['time_th1'][:interp_len], interp[var][:interp_len, i_bin],
         color='navy', linewidth=1.5, alpha=0.8)
ax2.set_title(f"INTERPOLATED: {var} (Bin {i_bin})", fontsize=15, color='navy')
ax2.grid(True, alpha=0.3)
ax2.set_xlabel("Time")
ax2.set_ylabel("Flux")

interp_data = interp[var][:interp_len, i_bin]
stats2 = f"""Points: {len(interp_data)}
Mean: {np.nanmean(interp_data):.3e}
Std: {np.nanstd(interp_data):.3e}
NaNs: {np.isnan(interp_data).sum()}"""
ax2.text(0.02, 0.98, stats2, transform=ax2.transAxes, va='top',
         bbox=dict(boxstyle="round", facecolor='lightblue', alpha=0.8), fontsize=9)

plt.tight_layout()
plt.show()

# ==== ZOOMED DETAIL ====
fig, (ax3, ax4) = plt.subplots(1, 2, figsize=(18, 8))

zoom_start = filled_len // 4
zoom_points = min(1000, filled_len - zoom_start, interp_len - zoom_start)
zoom_end = zoom_start + zoom_points

# Zoomed original
ax3.plot(filled['time_th1'][zoom_start:zoom_end], filled[var][zoom_start:zoom_end, i_bin],
         color='crimson', marker='o', markersize=2)
ax3.set_title(f"ORIGINAL ZOOMED", fontsize=14, color='darkred')
ax3.grid(True, alpha=0.3)

# Zoomed interpolated
ax4.plot(interp['time_th1'][zoom_start:zoom_end], interp[var][zoom_start:zoom_end, i_bin],
         color='navy', marker='s', markersize=2)
ax4.set_title(f"INTERPOLATED ZOOMED", fontsize=14, color='navy')
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==== SUMMARY ====
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"Variable: {var}")
print(f"Bin: {i_bin}")
print(f"Original points: {filled_len:,}")
print(f"Interpolated points: {interp_len:,}")
print("=" * 60)
