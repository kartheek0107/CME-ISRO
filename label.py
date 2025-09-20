import numpy as np
import pandas as pd
import os
from datetime import datetime

# === Paths ===
windows_dir = "final_window_ready_zscore"
output_dir = "labelled_windows_multiclass"
os.makedirs(output_dir, exist_ok=True)

# === Load CME/SEP Event Windows ===
event_df = pd.read_csv(r"C:\Users\Srinivas\PycharmProjects\PythonProject\cme_sep_event_windows.csv")
event_df["start"] = pd.to_datetime(event_df["start"])
event_df["end"] = pd.to_datetime(event_df["end"])
event_df["type"] = event_df["type"].str.lower()  # normalize

# === Loop through each file ===
for fname in sorted(os.listdir(windows_dir)):
    if not fname.endswith("_windows.npz"):
        continue

    print(f"📄 Processing: {fname}")
    fpath = os.path.join(windows_dir, fname)
    data = np.load(fpath, allow_pickle=True)

    time_array = pd.to_datetime(data["original_time"])
    window_indices = data["window_start_indices"]
    window_size = int(data["window_size"])
    n_windows = int(data["n_windows"])

    labels = []
    for idx in window_indices:
        start_time = time_array[idx]
        end_time = time_array[min(idx + window_size - 1, len(time_array) - 1)]

        overlapping = event_df[
            (event_df["start"] <= end_time) & (event_df["end"] >= start_time)
        ]

        if not overlapping.empty:
            if 'cme' in overlapping["type"].values:
                labels.append(2)
            elif 'sep' in overlapping["type"].values:
                labels.append(1)
            else:
                labels.append(0)
        else:
            labels.append(0)

    labels = np.array(labels)

    # Save updated .npz
    out_path = os.path.join(output_dir, fname.replace("_windows.npz", "_labelled.npz"))
    np.savez_compressed(
        out_path,
        windows=data["windows"],
        labels=labels,
        window_start_indices=window_indices,
        original_time=data["original_time"],
        feature_names=data["feature_names"]
    )

    print(f"✅ Saved: {out_path} | CME: {(labels==2).sum()} | SEP: {(labels==1).sum()} | Quiet: {(labels==0).sum()}")

print("\n🏁 Labelling complete! Multi-class labels assigned.")
