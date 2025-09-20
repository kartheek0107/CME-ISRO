import numpy as np
import pandas as pd
import os
from glob import glob
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from scipy import stats, signal
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

# === SETTINGS ===
npz_folder = "final_normalized_Z"
cme_csv = "cme_sep_event_windows.csv"
flux_key = "th1_integrated_flux_mod"
time_key = "time_th1"
n_bins = 50

# === LOAD CME WINDOWS ===
cme_df = pd.read_csv(cme_csv)
cme_df["start"] = pd.to_datetime(cme_df["start"])
cme_df["end"] = pd.to_datetime(cme_df["end"])
cme_windows = [(row["start"], row["end"]) for _, row in cme_df[cme_df["type"] == "CME"].iterrows()]


def get_cme_mask(times):
    """Create boolean mask for CME periods"""
    mask = np.zeros(len(times), dtype=bool)
    for start, end in cme_windows:
        mask |= (times >= start) & (times <= end)
    return mask


def method1_statistical_comparison(all_data):
    """Method 1: Compare flux distributions during CME vs non-CME periods"""
    print("\n🔬 Method 1: Statistical Comparison (CME vs Non-CME)")

    scores = []
    p_values = []
    effect_sizes = []

    for bin_idx in range(n_bins):
        cme_flux = []
        non_cme_flux = []

        for times, flux in all_data:
            cme_mask = get_cme_mask(times)
            bin_flux = flux[:, bin_idx]

            # Remove NaNs
            valid_mask = ~np.isnan(bin_flux)

            cme_data = bin_flux[cme_mask & valid_mask]
            non_cme_data = bin_flux[~cme_mask & valid_mask]

            if len(cme_data) > 0:
                cme_flux.extend(cme_data)
            if len(non_cme_data) > 0:
                non_cme_flux.extend(non_cme_data)

        if len(cme_flux) > 30 and len(non_cme_flux) > 30:
            # Kolmogorov-Smirnov test
            ks_stat, p_val = stats.ks_2samp(cme_flux, non_cme_flux)

            # Effect size (Cohen's d)
            mean_diff = np.mean(cme_flux) - np.mean(non_cme_flux)
            pooled_std = np.sqrt((np.var(cme_flux) + np.var(non_cme_flux)) / 2)
            cohen_d = mean_diff / pooled_std if pooled_std > 0 else 0

            scores.append(ks_stat)
            p_values.append(p_val)
            effect_sizes.append(abs(cohen_d))
        else:
            scores.append(0)
            p_values.append(1)
            effect_sizes.append(0)

    return np.array(scores), np.array(p_values), np.array(effect_sizes)


def method2_pre_during_post_analysis(all_data, hours_before=6, hours_after=6):
    """Method 2: Analyze flux behavior before, during, and after CME"""
    print("\n📊 Method 2: Pre/During/Post CME Analysis")

    response_scores = np.zeros(n_bins)
    recovery_scores = np.zeros(n_bins)

    for times, flux in all_data:
        for cme_start, cme_end in cme_windows:
            # Define analysis windows
            pre_start = cme_start - pd.Timedelta(hours=hours_before)
            post_end = cme_end + pd.Timedelta(hours=hours_after)

            # Get relevant data
            mask = (times >= pre_start) & (times <= post_end)
            if not mask.any():
                continue

            rel_times = times[mask]
            rel_flux = flux[mask]

            # Categorize time periods
            pre_mask = (rel_times >= pre_start) & (rel_times < cme_start)
            during_mask = (rel_times >= cme_start) & (rel_times <= cme_end)
            post_mask = (rel_times > cme_end) & (rel_times <= post_end)

            for bin_idx in range(n_bins):
                bin_flux = rel_flux[:, bin_idx]

                # Skip if too many NaNs
                if np.isnan(bin_flux).sum() > len(bin_flux) * 0.5:
                    continue

                # Calculate median flux for each period
                pre_flux = np.nanmedian(bin_flux[pre_mask]) if pre_mask.any() else np.nan
                during_flux = np.nanmedian(bin_flux[during_mask]) if during_mask.any() else np.nan
                post_flux = np.nanmedian(bin_flux[post_mask]) if post_mask.any() else np.nan

                # Response: change from pre to during
                if not np.isnan(pre_flux) and not np.isnan(during_flux) and pre_flux > 0:
                    response = abs(during_flux - pre_flux) / pre_flux
                    response_scores[bin_idx] += response

                # Recovery: how close post is to pre
                if not np.isnan(pre_flux) and not np.isnan(post_flux) and pre_flux > 0:
                    recovery = abs(post_flux - pre_flux) / pre_flux
                    recovery_scores[bin_idx] += recovery

    # Normalize by number of CME events
    n_events = len(cme_windows)
    if n_events > 0:
        response_scores /= n_events
        recovery_scores /= n_events

    return response_scores, recovery_scores


def method3_peak_detection(all_data):
    """Method 3: Detect and analyze flux peaks/spikes during CME"""
    print("🎯 Method 3: Peak/Spike Detection During CME")

    peak_scores = np.zeros(n_bins)
    spike_counts = np.zeros(n_bins)

    for times, flux in all_data:
        cme_mask = get_cme_mask(times)

        for bin_idx in range(n_bins):
            bin_flux = flux[:, bin_idx]

            # Skip bins with too few valid points
            valid_mask = ~np.isnan(bin_flux)
            if valid_mask.sum() < 10:
                continue

            # Standardize for peak detection
            scaler = StandardScaler()
            normalized_flux = scaler.fit_transform(
                bin_flux[valid_mask].reshape(-1, 1)
            ).flatten()

            # Find peaks at least 2σ above mean with prominence ≥1.5
            peaks, properties = signal.find_peaks(
                normalized_flux,
                height=2,
                prominence=1.5
            )

            # Map detected peaks back to the original time indices
            peak_indices = np.where(valid_mask)[0][peaks]
            peak_heights = properties['peak_heights']  # same length as peaks

            # Determine which peaks occur during CME
            in_cme = cme_mask[peak_indices]            # boolean mask over peaks
            n_cme_peaks = in_cme.sum()

            if n_cme_peaks > 0:
                # Average height of those CME peaks
                cme_peak_heights = peak_heights[in_cme]
                peak_scores[bin_idx]  += np.mean(cme_peak_heights)
                spike_counts[bin_idx] += n_cme_peaks

    return peak_scores, spike_counts

def method4_machine_learning_importance(all_data):
    """Method 4: Use Random Forest to find feature importance"""
    print("\n🤖 Method 4: Machine Learning Feature Importance")

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_score

    # Prepare data for ML
    X_list = []
    y_list = []

    for times, flux in all_data:
        cme_mask = get_cme_mask(times)

        # Skip if no CME periods
        if not cme_mask.any():
            continue

        # Create balanced dataset
        cme_indices = np.where(cme_mask)[0]
        non_cme_indices = np.where(~cme_mask)[0]

        # Sample equal numbers
        n_samples = min(len(cme_indices), len(non_cme_indices))
        if n_samples < 10:
            continue

        cme_sample = np.random.choice(cme_indices, n_samples, replace=False)
        non_cme_sample = np.random.choice(non_cme_indices, n_samples, replace=False)

        indices = np.concatenate([cme_sample, non_cme_sample])

        X_list.append(flux[indices])
        y_list.append(cme_mask[indices])

    if not X_list:
        return np.zeros(n_bins)

    # Combine all data
    X = np.vstack(X_list)
    y = np.concatenate(y_list)

    # Remove columns with too many NaNs
    valid_bins = []
    for i in range(n_bins):
        if np.isnan(X[:, i]).sum() < len(X) * 0.5:
            valid_bins.append(i)

    X_clean = X[:, valid_bins]

    # Impute remaining NaNs
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_clean = imputer.fit_transform(X_clean)

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_clean, y)

    # Get feature importance
    importance = np.zeros(n_bins)
    importance[valid_bins] = rf.feature_importances_

    return importance


def method5_wavelet_analysis(all_data):
    """Method 5: Wavelet analysis to detect CME-related frequency changes"""
    print("\n🌊 Method 5: Wavelet Transform Analysis")

    from scipy import signal as sp_signal

    wavelet_scores = np.zeros(n_bins)

    for times, flux in all_data:
        cme_mask = get_cme_mask(times)

        if not cme_mask.any():
            continue

        for bin_idx in range(n_bins):
            bin_flux = flux[:, bin_idx]

            # Skip if too many NaNs
            valid_mask = ~np.isnan(bin_flux)
            if valid_mask.sum() < 100:
                continue

            # Interpolate to regular grid
            valid_flux = bin_flux[valid_mask]

            # Compute continuous wavelet transform
            widths = np.arange(1, 31)  # Different scales
            try:
                cwt_matrix = sp_signal.cwt(valid_flux, sp_signal.ricker, widths)

                # Compare power during CME vs non-CME
                cme_power = np.mean(np.abs(cwt_matrix[:, cme_mask[valid_mask]]))
                non_cme_power = np.mean(np.abs(cwt_matrix[:, ~cme_mask[valid_mask]]))

                if non_cme_power > 0:
                    wavelet_scores[bin_idx] += cme_power / non_cme_power
            except:
                continue

    return wavelet_scores


# === MAIN ANALYSIS ===
# Load and prepare data
npz_files = sorted(glob(os.path.join(npz_folder, "*.npz")))
file_dates = []

for f in npz_files:
    basename = os.path.basename(f)
    try:
        date_str = basename.split('_')[0]
        file_date = datetime.strptime(date_str, '%Y%m%d')
        file_dates.append((f, file_date))
    except:
        continue

# Filter for August-December 2024
analysis_start = datetime(2024, 8, 1)
analysis_end = datetime(2024, 12, 31)
selected_files = [f for f, d in file_dates if analysis_start <= d <= analysis_end]

print(f"Loading {len(selected_files)} files from Aug-Dec 2024...")

# Load all data
all_data = []
for file_path in selected_files:
    try:
        data = np.load(file_path, allow_pickle=True)
        flux = data[flux_key]
        time_arr = data[time_key]

        # Convert times
        if isinstance(time_arr[0], (int, np.integer, float, np.floating)):
            times = pd.to_datetime(time_arr, unit='s')
        else:
            times = pd.to_datetime(time_arr)

        # Ensure matching lengths
        min_len = min(len(times), len(flux))
        times = times[:min_len]
        flux = flux[:min_len]

        all_data.append((times, flux))

    except Exception as e:
        print(f"Error loading {os.path.basename(file_path)}: {e}")

print(f"Successfully loaded {len(all_data)} files")

# === RUN ALL METHODS ===
# Method 1: Statistical comparison
ks_scores, p_values, effect_sizes = method1_statistical_comparison(all_data)

# Method 2: Pre/During/Post analysis
response_scores, recovery_scores = method2_pre_during_post_analysis(all_data)

# Method 3: Peak detection
peak_scores, spike_counts = method3_peak_detection(all_data)

# Method 4: ML importance
ml_importance = method4_machine_learning_importance(all_data)

# Method 5: Wavelet analysis
wavelet_scores = method5_wavelet_analysis(all_data)


# === COMBINE RESULTS ===
# Normalize all scores to [0, 1]
def normalize_scores(scores):
    if np.max(scores) > 0:
        return scores / np.max(scores)
    return scores


# Create ensemble score
ensemble_weights = {
    'statistical': 0.2,
    'response': 0.2,
    'peaks': 0.2,
    'ml': 0.2,
    'wavelet': 0.2
}

ensemble_score = (
        ensemble_weights['statistical'] * normalize_scores(ks_scores) +
        ensemble_weights['response'] * normalize_scores(response_scores) +
        ensemble_weights['peaks'] * normalize_scores(peak_scores) +
        ensemble_weights['ml'] * normalize_scores(ml_importance) +
        ensemble_weights['wavelet'] * normalize_scores(wavelet_scores)
)

# Get top bins
top_bins = np.argsort(ensemble_score)[-10:][::-1]

# === VISUALIZATION ===
fig, axes = plt.subplots(3, 2, figsize=(16, 14))
fig.suptitle('Multi-Method CME Impact Analysis on Energy Bins', fontsize=16)

# Plot 1: Statistical Significance
ax = axes[0, 0]
bars = ax.bar(np.arange(n_bins), -np.log10(p_values + 1e-10), alpha=0.7)
ax.axhline(y=-np.log10(0.05), color='r', linestyle='--', label='p=0.05')
ax.set_title('Statistical Significance (-log10 p-value)')
ax.set_xlabel('Energy Bin')
ax.set_ylabel('-log10(p-value)')
ax.legend()

# Highlight significant bins
for i, p in enumerate(p_values):
    if p < 0.05:
        bars[i].set_color('red')

# Plot 2: Effect Sizes
ax = axes[0, 1]
ax.bar(np.arange(n_bins), effect_sizes, alpha=0.7)
ax.set_title("Cohen's d Effect Size")
ax.set_xlabel('Energy Bin')
ax.set_ylabel('Effect Size')

# Plot 3: CME Response
ax = axes[1, 0]
ax.bar(np.arange(n_bins), response_scores, alpha=0.7, color='orange')
ax.set_title('CME Response (Relative Change)')
ax.set_xlabel('Energy Bin')
ax.set_ylabel('Response Score')

# Plot 4: Peak Analysis
ax = axes[1, 1]
ax.bar(np.arange(n_bins), spike_counts, alpha=0.7, color='green')
ax.set_title('Spike Count During CME')
ax.set_xlabel('Energy Bin')
ax.set_ylabel('Number of Spikes')

# Plot 5: ML Importance
ax = axes[2, 0]
ax.bar(np.arange(n_bins), ml_importance, alpha=0.7, color='purple')
ax.set_title('Machine Learning Feature Importance')
ax.set_xlabel('Energy Bin')
ax.set_ylabel('Importance Score')

# Plot 6: Ensemble Score
ax = axes[2, 1]
bars = ax.bar(np.arange(n_bins), ensemble_score, alpha=0.7, color='darkblue')
for idx in top_bins:
    bars[idx].set_color('red')
    ax.text(idx, ensemble_score[idx] + 0.01, str(idx), ha='center', fontsize=8)
ax.set_title('Ensemble Score (All Methods Combined)')
ax.set_xlabel('Energy Bin')
ax.set_ylabel('Combined Score')

plt.tight_layout()
plt.show()

# === PRINT DETAILED RESULTS ===
print("\n" + "=" * 80)
print("🏆 TOP 10 ENERGY BINS MOST AFFECTED BY CME EVENTS")
print("=" * 80)
print(
    f"{'Rank':>4} | {'Bin':>4} | {'Ensemble':>9} | {'p-value':>9} | {'Effect':>8} | {'Response':>9} | {'Spikes':>7} | {'ML Imp':>8}")
print("-" * 80)

for rank, idx in enumerate(top_bins, 1):
    print(f"{rank:4d} | {idx:4d} | {ensemble_score[idx]:9.3f} | "
          f"{p_values[idx]:9.3e} | {effect_sizes[idx]:8.3f} | "
          f"{response_scores[idx]:9.3f} | {int(spike_counts[idx]):7d} | "
          f"{ml_importance[idx]:8.3f}")

# === CONSENSUS ANALYSIS ===
print("\n📈 CONSENSUS ANALYSIS:")
print("Bins that appear in top 10 for multiple methods:")

# Check which bins are top performers in each method
top_n = 10
method_tops = {
    'Statistical': np.argsort(ks_scores)[-top_n:],
    'Effect Size': np.argsort(effect_sizes)[-top_n:],
    'Response': np.argsort(response_scores)[-top_n:],
    'Peaks': np.argsort(peak_scores)[-top_n:],
    'ML': np.argsort(ml_importance)[-top_n:],
    'Wavelet': np.argsort(wavelet_scores)[-top_n:]
}

# Count appearances
bin_appearances = {}
for method, tops in method_tops.items():
    for bin_idx in tops:
        if bin_idx not in bin_appearances:
            bin_appearances[bin_idx] = []
        bin_appearances[bin_idx].append(method)

# Print bins that appear in multiple methods
for bin_idx, methods in sorted(bin_appearances.items(), key=lambda x: len(x[1]), reverse=True):
    if len(methods) >= 3:
        print(f"  Bin {bin_idx}: appears in {len(methods)} methods - {', '.join(methods)}")

# Save comprehensive results
np.savez('comprehensive_cme_analysis_results.npz',
         ensemble_score=ensemble_score,
         ks_scores=ks_scores,
         p_values=p_values,
         effect_sizes=effect_sizes,
         response_scores=response_scores,
         recovery_scores=recovery_scores,
         peak_scores=peak_scores,
         spike_counts=spike_counts,
         ml_importance=ml_importance,
         wavelet_scores=wavelet_scores,
         top_bins=top_bins,
         method_tops=method_tops)

print("\n💾 Results saved to 'comprehensive_cme_analysis_results.npz'")