import numpy as np
import pandas as pd
from spacepy import pycdf

# — your existing list of top bins —
top_bins = [6, 15, 16, 17, 25, 27, 28, 29, 30, 35]

# — pick one representative CDF file from your selected_files list —
example_cdf = selected_files[0]   # e.g. 'AL1_ASW91_L2_TH1_20240805_XXXXX_V00.cdf'

# — open it with SpacePy —
cdf = pycdf.CDF(example_cdf)

# — inspect its variables so you can spot the energy‐center array —
print("Available variables in CDF:")
for k in cdf.keys():
    print("  ", k)

# — assume the energy‐center array is named 'ENERGY_BINS' (adjust if different) —
energy_centers = np.array(cdf['ENERGY_BINS'])  # shape should be (n_bins,)

# — build and show your mapping —
df = pd.DataFrame({
    'bin_index': top_bins,
    'energy_center': energy_centers[top_bins]
})

print("\n🏷  Top CME-sensitive bins → central energy values:")
print(df.to_string(index=False))
