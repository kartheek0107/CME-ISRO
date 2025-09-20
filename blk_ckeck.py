import numpy as np
import matplotlib.pyplot as plt

# ==== SETTINGS ====
var = "blk_proton_density"  # 👈 change this to test other BLK vars
filled_path = "filledD/20241201_filled.npz"
interp_path = "final_combined/20241201_final.npz"

# ==== LOAD FILES ====
filled = np.load(filled_path, allow_pickle=True)
interp = np.load(interp_path, allow_pickle=True)

# ==== LENGTH CHECK ====
filled_len = min(len(filled['time_blk']), filled[var].shape[0])
interp_len = min(len(interp['time_th1']), interp[var].shape[0])

# ==== SIDE-BY-SIDE PLOTS ====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# ---- ORIGINAL ----
ax1.plot(filled['time_blk'][:filled_len], filled[var][:filled_len],
         color='crimson', linewidth=1.5, alpha=0.8)
ax1.set_title(f"ORIGINAL DATA\n{var}", fontsize=16, fontweight='bold', color='darkred')
ax1.set_xlabel("Time Index", fontsize=12)
ax1.set_ylabel("Value", fontsize=12)
ax1.grid(True, alpha=0.3)

# Stats box
orig_data = filled[var][:filled_len]
orig_stats = f"""Statistics:
Points: {len(orig_data):,}
Mean: {np.nanmean(orig_data):.3e}
Std: {np.nanstd(orig_data):.3e}
Min: {np.nanmin(orig_data):.3e}
Max: {np.nanmax(orig_data):.3e}
NaNs: {np.isnan(orig_data).sum()}"""

ax1.text(0.02, 0.98, orig_stats, transform=ax1.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8),
         fontsize=9)

# ---- INTERPOLATED ----
ax2.plot(interp['time_th1'][:interp_len], interp[var][:interp_len],
         color='navy', linewidth=1.5, alpha=0.8)
ax2.set_title(f"INTERPOLATED DATA\n{var}", fontsize=16, fontweight='bold', color='darkblue')
ax2.set_xlabel("Time Index", fontsize=12)
ax2.set_ylabel("Value", fontsize=12)
ax2.grid(True, alpha=0.3)

interp_data = interp[var][:interp_len]
interp_stats = f"""Statistics:
Points: {len(interp_data):,}
Mean: {np.nanmean(interp_data):.3e}
Std: {np.nanstd(interp_data):.3e}
Min: {np.nanmin(interp_data):.3e}
Max: {np.nanmax(interp_data):.3e}
NaNs: {np.isnan(interp_data).sum()}"""

ax2.text(0.02, 0.98, interp_stats, transform=ax2.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
         fontsize=9)

plt.tight_layout()
plt.show()

# ==== ZOOMED VIEW ====
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(18, 8))

zoom_start = filled_len // 4
zoom_points = min(1000, filled_len - zoom_start, interp_len - zoom_start)
zoom_end = zoom_start + zoom_points

# --- Original Zoomed
ax3.plot(filled['time_blk'][zoom_start:zoom_end], filled[var][zoom_start:zoom_end],
         color='crimson', linewidth=2, alpha=0.8, marker='o', markersize=2)
ax3.set_title(f"ORIGINAL - DETAILED VIEW\nPoints {zoom_start} to {zoom_end}",
              fontsize=14, fontweight='bold', color='darkred')
ax3.set_xlabel("Time Index", fontsize=12)
ax3.set_ylabel("Value", fontsize=12)
ax3.grid(True, alpha=0.3)

# --- Interpolated Zoomed
ax4.plot(interp['time_th1'][zoom_start:zoom_end], interp[var][zoom_start:zoom_end],
         color='navy', linewidth=2, alpha=0.8, marker='s', markersize=2)
ax4.set_title(f"INTERPOLATED - DETAILED VIEW\nPoints {zoom_start} to {zoom_end}",
              fontsize=14, fontweight='bold', color='darkblue')
ax4.set_xlabel("Time Index", fontsize=12)
ax4.set_ylabel("Value", fontsize=12)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ==== SUMMARY ====
print("="*60)
print("COMPARISON SUMMARY")
print("="*60)
print(f"Variable: {var}")
print(f"Original points:     {filled_len:,}")
print(f"Interpolated points: {interp_len:,}")
print("="*60)
