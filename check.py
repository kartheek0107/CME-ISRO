import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta

# === CONFIGURATION ===
file_path = "labelled_windows_multiclass/20240803_labelled.npz"  # Change to your file
features_to_plot = ["proton_density", "tratio", "entropy","proton_thermal","speed_range","alpha_density"]
label_colors = {"quiet": "green", "sep": "orange", "cme": "red"}
line_width = 0.8

# === Load Data ===
data = np.load(file_path, allow_pickle=True)
windows = data["windows"]  # shape (N, 1024, 20)
start_indices = data["window_start_indices"]
time_all = data["original_time"]
labels = data["labels"]
feature_names = data["feature_names"]

# === Extract Indices ===
feature_indices = [feature_names.tolist().index(name) for name in features_to_plot]

# === Reconstruct Signal with Ramp Weighting ===
T = len(time_all)
recon = np.zeros((T, len(feature_indices)))
weight = np.zeros((T, 1))

window_size = 1024
stride = 128
overlap = window_size - stride
ramp = np.ones(window_size)

# Create ramp taper at both ends
if overlap > 0:
    ramp[:overlap] = np.linspace(1/(overlap+1), 1, overlap)
    ramp[-overlap:] = np.linspace(1, 1/(overlap+1), overlap)

# Reconstruct with weighted sum
for w_idx, start in enumerate(start_indices):
    end = start + window_size
    for i, f_idx in enumerate(feature_indices):
        recon[start:end, i] += windows[w_idx, :, f_idx] * ramp
    weight[start:end] += ramp.reshape(-1, 1)

# Normalize by total weight
recon /= (weight + 1e-8)
times = np.array([datetime.strptime(t, "%Y-%m-%d %H:%M:%S") if isinstance(t, str) else t for t in time_all])

# === Plotting ===
plt.figure(figsize=(18, 5))
for i, name in enumerate(features_to_plot):
    plt.plot(times, recon[:, i], label=name, linewidth=line_width)

# Overlay labels
for start, lbl in zip(start_indices, labels):
    label_name = ["quiet", "sep", "cme"][lbl]
    label_color = label_colors[label_name]
    end = start + window_size
    plt.axvspan(times[start], times[min(end, len(times)-1)],
                color=label_color, alpha=0.15, lw=0)

plt.title("🧪 Sanity Check: Ramped Features + Label Overlays")
plt.xlabel("Time")
plt.ylabel("Feature Value")
plt.legend()
plt.grid(True, alpha=0.3)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
plt.tight_layout()
plt.show()
