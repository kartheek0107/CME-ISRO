import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# === SETTINGS ===
file_path = "final_normalized_Z/20240813_final_norm.npz"
flux_key = "th1_integrated_flux_mod"
time_key = "time_th1"
n_bins = 50
cme_start_utc = "2024-08-13T00:35:00"

# === LOAD DATA ===
data = np.load(file_path, allow_pickle=True)
flux = data[flux_key]                   # shape: (time, 50)
time_arr = data[time_key]               # shape: (time,)
flux = flux[:len(time_arr), :]          # alignment

# === TIME HANDLING ===
parsed_times = np.array(time_arr)
target_time = datetime.fromisoformat(cme_start_utc)

# === FIND INDEX FOR CME START ===
time_deltas = np.abs(parsed_times - target_time)
cme_idx = int(np.argmin(time_deltas))

# === DEFINE WINDOWS ===
window_size = 20  # Number of time points to average before/after
pre_start = max(0, cme_idx - window_size)
pre_end = cme_idx
post_start = cme_idx
post_end = min(len(parsed_times), cme_idx + window_size)

# === FLUX CHANGE SCORE ===
change_scores = []
for b in range(n_bins):
    pre_flux = np.nanmean(flux[pre_start:pre_end, b])
    post_flux = np.nanmean(flux[post_start:post_end, b])

    if np.isnan(pre_flux) or np.isnan(post_flux):
        score = 0
    elif pre_flux < 1e-6 and post_flux < 1e-6:
        score = 0
    else:
        score = post_flux - pre_flux  # absolute increase
    change_scores.append(score)

# === RANK BINS ===
change_scores = np.array(change_scores)
top_bins = np.argsort(change_scores)[-8:][::-1]

# === PLOT ===
plt.figure(figsize=(12, 6))
plt.plot(np.arange(n_bins), change_scores, marker='o', label="Flux Increase (Post - Pre)")
plt.scatter(top_bins, change_scores[top_bins], color='red', label="Top Responders")
for idx in top_bins:
    plt.text(idx, change_scores[idx]*1.05, str(idx), ha='center', fontsize=9)
plt.title("Energy Bins Activated Starting From 09:36 UTC — 2024-08-03", fontsize=14)
plt.xlabel("Energy Bin Index (0–49)")
plt.ylabel("Flux Change After CME (Absolute)")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# === PRINT RESULTS ===
print("\n🚀 Top Energy Bins Activated After 09:36 UTC:")
for idx in top_bins:
    print(f"Bin {idx:2d} | ΔFlux = {change_scores[idx]:+.3e}")
