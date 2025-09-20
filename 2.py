import numpy as np
import matplotlib.pyplot as plt

# Load filled (before interpolation) and interpolated file
filled = np.load("filledD/20240514_filled.npz", allow_pickle=True)
interp = np.load("final_combined/20240514_final.npz", allow_pickle=True)

var = "th2_integrated_flux_mod"
i_bin = 15  # Choose a sector or energy bin index

# Ensure arrays have matching dimensions
filled_len = min(len(filled['time_th1']), filled[var].shape[0])
interp_len = min(len(interp['time_th1']), interp[var].shape[0])

# Create side-by-side plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

# Original Data Plot
ax1.plot(filled['time_th1'][:filled_len], filled[var][:filled_len, i_bin],
         color='crimson', linewidth=1.5, alpha=0.8)
ax1.set_title(f"ORIGINAL DATA\n{var} [Bin {i_bin}]", fontsize=16, fontweight='bold', color='darkred')
ax1.set_xlabel("Time Index", fontsize=12)
ax1.set_ylabel("Flux", fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis='both', which='major', labelsize=10)

# Add statistics box for original
orig_data = filled[var][:filled_len, i_bin]
orig_stats = f"""Statistics:
Points: {len(orig_data):,}
Mean: {np.mean(orig_data):.3e}
Std: {np.std(orig_data):.3e}
Min: {np.min(orig_data):.3e}
Max: {np.max(orig_data):.3e}
NaN count: {np.sum(np.isnan(orig_data))}"""

ax1.text(0.02, 0.98, orig_stats, transform=ax1.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='mistyrose', alpha=0.8),
         fontsize=9)

# Interpolated Data Plot
ax2.plot(interp['time_th1'][:interp_len], interp[var][:interp_len, i_bin],
         color='navy', linewidth=1.5, alpha=0.8)
ax2.set_title(f"INTERPOLATED DATA\n{var} [Bin {i_bin}]", fontsize=16, fontweight='bold', color='darkblue')
ax2.set_xlabel("Time Index", fontsize=12)
ax2.set_ylabel("Flux", fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.tick_params(axis='both', which='major', labelsize=10)

# Add statistics box for interpolated
interp_data = interp[var][:interp_len, i_bin]
interp_stats = f"""Statistics:
Points: {len(interp_data):,}
Mean: {np.mean(interp_data):.3e}
Std: {np.std(interp_data):.3e}
Min: {np.min(interp_data):.3e}
Max: {np.max(interp_data):.3e}
NaN count: {np.sum(np.isnan(interp_data))}"""

ax2.text(0.02, 0.98, interp_stats, transform=ax2.transAxes,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
         fontsize=9)

plt.tight_layout()
plt.show()

# Create detailed zoom views
fig2, (ax3, ax4) = plt.subplots(1, 2, figsize=(18, 8))

# Zoom parameters
zoom_start = len(filled['time_th1']) // 4
zoom_points = min(1000, filled_len - zoom_start, interp_len - zoom_start)
zoom_end = zoom_start + zoom_points

# Original Data - Zoomed
time_zoom_orig = filled['time_th1'][zoom_start:zoom_end]
data_zoom_orig = filled[var][zoom_start:zoom_end, i_bin]
ax3.plot(time_zoom_orig, data_zoom_orig,
         color='crimson', linewidth=2, alpha=0.8, marker='o', markersize=2)
ax3.set_title(f"ORIGINAL - DETAILED VIEW\nPoints {zoom_start} to {zoom_end}",
              fontsize=14, fontweight='bold', color='darkred')
ax3.set_xlabel("Time Index", fontsize=12)
ax3.set_ylabel("Flux", fontsize=12)
ax3.grid(True, alpha=0.3)

# Interpolated Data - Zoomed
time_zoom_interp = interp['time_th1'][zoom_start:zoom_end]
data_zoom_interp = interp[var][zoom_start:zoom_end, i_bin]
ax4.plot(time_zoom_interp, data_zoom_interp,
         color='navy', linewidth=2, alpha=0.8, marker='s', markersize=2)
ax4.set_title(f"INTERPOLATED - DETAILED VIEW\nPoints {zoom_start} to {zoom_end}",
              fontsize=14, fontweight='bold', color='darkblue')
ax4.set_xlabel("Time Index", fontsize=12)
ax4.set_ylabel("Flux", fontsize=12)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Individual full-screen plots for even better clarity
# Full-screen Original
plt.figure(figsize=(16, 10))
plt.plot(filled['time_th1'][:filled_len], filled[var][:filled_len, i_bin],
         color='crimson', linewidth=1.8, alpha=0.8)
plt.title(f"ORIGINAL DATA - {var} [Bin {i_bin}]", fontsize=20, fontweight='bold', color='darkred', pad=20)
plt.xlabel("Time Index", fontsize=14)
plt.ylabel("Flux", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Full-screen Interpolated
plt.figure(figsize=(16, 10))
plt.plot(interp['time_th1'][:interp_len], interp[var][:interp_len, i_bin],
         color='navy', linewidth=1.8, alpha=0.8)
plt.title(f"INTERPOLATED DATA - {var} [Bin {i_bin}]", fontsize=20, fontweight='bold', color='darkblue', pad=20)
plt.xlabel("Time Index", fontsize=14)
plt.ylabel("Flux", fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("="*60)
print("COMPARISON SUMMARY")
print("="*60)
print(f"Original data points: {filled_len:,}")
print(f"Interpolated data points: {interp_len:,}")
print(f"Variable: {var}")
print(f"Bin index: {i_bin}")
print("="*60)