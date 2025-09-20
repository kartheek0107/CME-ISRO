import os
import numpy as np

# === Paths ===
input_dir = "final_normalized_Z"
output_dir = "final_window_ready"
os.makedirs(output_dir, exist_ok=True)

# === Window parameters ===
WINDOW_SIZE = 1024
STRIDE = 128
N_FEATURES = 20

# === Bins to extract ===
th1_bins = [6, 15, 28, 35, 42]
th2_bins = [6, 15, 28, 35, 42]


# === Rolling standard deviation ===
def rolling_std(arr, window=64):
    """Calculate rolling standard deviation with specified window"""
    result = np.zeros_like(arr)
    arr_padded = np.pad(arr, (window // 2, window // 2), mode='edge')

    for i in range(len(arr)):
        window_data = arr_padded[i:i + window]
        result[i] = np.std(window_data)

    return result


# === Calculate derived parameters ===
def calculate_derived_parameters(data, T_actual):
    """Calculate Sp, Tratio, and speed_range from BLK data"""

    # Get BLK parameters - use only T_actual timesteps
    T_p = data["blk_proton_thermal"].flatten()[:T_actual]
    n_p = data["blk_proton_density"].flatten()[:T_actual]
    V = data["blk_proton_bulk_speed"].flatten()[:T_actual]

    # Handle NaN/zero values in the data
    n_p = np.where(n_p <= 0, 1e-10, n_p)  # Avoid zero/negative density
    T_p = np.where(T_p <= 0, 1e-10, T_p)  # Avoid zero/negative temperature

    # 1. Proton Specific Entropy: Sp = T_p / n_p^(2/3)
    Sp = T_p / (n_p ** (2 / 3))

    # 2. Temperature Ratio: T_ratio = T_p / T_exp
    Texp = ((V / 258) ** 3.113)
    T_exp = np.maximum(Texp, 1e-10)
    Tratio = T_p / Texp

    # 3. Speed range - Rolling standard deviation of bulk speed
    speed_range = rolling_std(V, window=64)

    return Sp.reshape(-1, 1), Tratio.reshape(-1, 1), speed_range.reshape(-1, 1)


# === Create combined masks ===
def create_combined_masks(data, T):
    """Create combined masks for th1, th2, and blk data"""
    # For th1: combine masks across selected bins
    th1_mask = data["th1_integrated_flux_mod_mask"][:T, th1_bins]
    mask_th1 = np.any(th1_mask, axis=1).astype(float).reshape(-1, 1)

    # For th2: combine masks across selected bins
    th2_mask = data["th2_integrated_flux_mod_mask"][:T, th2_bins]
    mask_th2 = np.any(th2_mask, axis=1).astype(float).reshape(-1, 1)

    # For blk: combine all blk masks
    blk_masks = [
        data["blk_proton_density_mask"][:T],
        data["blk_proton_bulk_speed_mask"][:T],
        data["blk_proton_thermal_mask"][:T],
        data["blk_alpha_density_mask"][:T]
    ]
    mask_blk = np.any(np.column_stack(blk_masks), axis=1).astype(float).reshape(-1, 1)

    return mask_th1, mask_th2, mask_blk


# === Create sliding windows ===
def create_windows(features, window_size, stride):
    """Create sliding windows from features array"""
    T, n_feats = features.shape
    n_windows = (T - window_size) // stride + 1

    if n_windows <= 0:
        return np.array([]), np.array([])

    windows = np.zeros((n_windows, window_size, n_feats))
    window_start_indices = []

    for i in range(n_windows):
        start = i * stride
        end = start + window_size
        windows[i] = features[start:end]
        window_start_indices.append(start)

    return windows, np.array(window_start_indices)


# === Loop through all files ===
for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith("_final_norm.npz"):
        continue

    try:
        fpath = os.path.join(input_dir, fname)
        data = np.load(fpath, allow_pickle=True)

        # Get array dimensions and check consistency
        time_len = len(data["time_th1"])
        th1_len = data["th1_integrated_flux_mod"].shape[0]
        th2_len = data["th2_integrated_flux_mod"].shape[0]
        blk_density_len = len(data["blk_proton_density"])

        # Check special cases like th2_integrated_flux_s15_mod
        print(f"\n📄 Processing {fname}")
        print(f"   Checking array lengths...")

        # Find minimum length
        T = min(time_len, th1_len, th2_len, blk_density_len)

        print(f"   Time: {time_len}, TH1: {th1_len}, TH2: {th2_len}, BLK: {blk_density_len}")
        print(f"   Using length: {T}")

        # Skip files with insufficient data
        if T < WINDOW_SIZE:
            print(f"⚠️ Skipped: only {T} timesteps (need {WINDOW_SIZE})")
            continue

        # --- Extract data with consistent length ---
        th1 = data["th1_integrated_flux_mod"][:T, th1_bins]
        th2 = data["th2_integrated_flux_mod"][:T, th2_bins]

        # --- BLK parameters ---
        blk_vars = [
            data["blk_proton_density"][:T].reshape(-1, 1),
            data["blk_proton_bulk_speed"][:T].reshape(-1, 1),
            data["blk_proton_thermal"][:T].reshape(-1, 1),
            data["blk_alpha_density"][:T].reshape(-1, 1),
        ]

        # --- Calculate Derived Features ---
        entropy, tratio, speed_range = calculate_derived_parameters(data, T)

        # --- Create combined masks ---
        mask_th1, mask_th2, mask_blk = create_combined_masks(data, T)

        # --- Stack all features ---
        final_features = np.hstack([
            th1, th2,  # 10 features (5 each)
            *blk_vars,  # 4 features
            entropy, tratio, speed_range,  # 3 features
            mask_th1, mask_th2, mask_blk  # 3 features
        ])  # Total: 20 features

        assert final_features.shape[1] == N_FEATURES, f"Expected {N_FEATURES} features, got {final_features.shape[1]}"

        # Check for any NaN/Inf values
        nan_count = np.isnan(final_features).sum()
        inf_count = np.isinf(final_features).sum()
        if nan_count > 0 or inf_count > 0:
            print(f"   Warning: {nan_count} NaN, {inf_count} Inf values found")

        # --- Create sliding windows ---
        windows, window_starts = create_windows(final_features, WINDOW_SIZE, STRIDE)

        if len(windows) == 0:
            print(f"⚠️ No windows created")
            continue

        # --- Save ---
        out_name = fname.replace("_final_norm.npz", "_windows.npz")
        np.savez_compressed(
            os.path.join(output_dir, out_name),
            windows=windows,
            window_start_indices=window_starts,
            original_time=data["time_th1"][:T],
            window_size=WINDOW_SIZE,
            stride=STRIDE,
            n_windows=len(windows),
            total_timesteps=T,
            feature_names=[
                "th1_bin6", "th1_bin15", "th1_bin28", "th1_bin35", "th1_bin42",
                "th2_bin6", "th2_bin15", "th2_bin28", "th2_bin35", "th2_bin42",
                "proton_density", "proton_bulk_speed", "proton_thermal", "alpha_density",
                "entropy", "tratio", "speed_range",
                "mask_th1", "mask_th2", "mask_blk"
            ]
        )

        print(f"✅ Saved: {out_name}")
        print(f"   - Windows: {windows.shape}")
        print(f"   - Value range: [{np.min(windows):.2e}, {np.max(windows):.2e}]")

    except Exception as e:
        print(f"❌ Failed: {fname} — {e}")
        import traceback

        traceback.print_exc()

print("\n" + "=" * 60)
print("Processing complete!")