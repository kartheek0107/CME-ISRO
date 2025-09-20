import numpy as np
import matplotlib.pyplot as plt

# === Settings ===
file_path = "final_window_ready_zscore/20240803_windows.npz"  # 👈 Change to your desired file
window_index =120# Set which window to plot (0 to n_windows - 1)
features_to_plot = ["th1_bin6", "th2_bin6", "proton_density", "entropy",'tratio','speed_range'] # 👈 Select features for clarity

# === Load file ===
data = np.load(file_path, allow_pickle=True)
windows = data["windows"]  # shape: (N_windows, 1024, 20)
feat_names = data["feature_names"]
time = data["original_time"]

# === Verify ===
print(f"File: {file_path}")
print(f"Windows: {windows.shape}")
print(f"Available Features: {feat_names}")

# === Find indices of features to plot ===
plot_indices = [i for i, f in enumerate(feat_names) if f in features_to_plot]
if not plot_indices:
    raise ValueError("No matching features found for plotting.")

# === Get window data ===
win = windows[window_index]  # shape: (1024, 20)

# === Plot ===
plt.figure(figsize=(14, 6))
for idx in plot_indices:
    plt.plot(win[:, idx], label=feat_names[idx])

plt.title(f"Window {window_index} — File: {file_path.split('/')[-1]}")
plt.xlabel("Timestep in Window")
plt.ylabel("Value")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
