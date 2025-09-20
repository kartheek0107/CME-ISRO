import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Load one labelled file
data = np.load("labelled_windows_multiclass/20240804_labelled.npz", allow_pickle=True)

# Plot distribution of labels
labels = data['labels']
unique, counts = np.unique(labels, return_counts=True)
for u, c in zip(unique, counts):
    cls = {0: "Quiet", 1: "SEP", 2: "CME"}.get(u, "Unknown")
    print(f"{cls}: {c} windows")

# Optional: overlay a few example windows from each class
for cls in [0, 1, 2]:
    idx = np.where(labels == cls)[0]
    if len(idx) == 0: continue
    sample = data["windows"][idx[0]]  # shape (1024, 20)
    plt.plot(sample[:, 0], label=f"Label {cls}")  # visualize one feature
plt.legend(); plt.title("Sample window by class"); plt.show()
