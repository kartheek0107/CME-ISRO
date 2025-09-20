import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class WindowAnalyzer:
    def __init__(self, original_dir="final_normalized_Z", window_dir="final_window_ready"):
        self.original_dir = original_dir
        self.window_dir = window_dir
        self.feature_names = [
            "th1_bin6", "th1_bin15", "th1_bin28", "th1_bin35", "th1_bin42",
            "th2_bin6", "th2_bin15", "th2_bin28", "th2_bin35", "th2_bin42",
            "proton_density", "proton_bulk_speed", "proton_thermal", "alpha_density",
            "entropy", "tratio", "speed_range",
            "mask_th1", "mask_th2", "mask_blk"
        ]

    def get_file_pairs(self):
        """Get pairs of original and windowed files"""
        pairs = []
        if not os.path.exists(self.window_dir):
            print(f"❌ Window directory {self.window_dir} not found!")
            return pairs

        for window_file in os.listdir(self.window_dir):
            if window_file.endswith("_windows.npz"):
                base_name = window_file.replace("_windows.npz", "")
                original_file = base_name + "_final_norm.npz"

                if os.path.exists(os.path.join(self.original_dir, original_file)):
                    pairs.append((original_file, window_file))
        return pairs

    def load_data(self, original_file, window_file):
        """Load both original and windowed data"""
        try:
            orig_path = os.path.join(self.original_dir, original_file)
            win_path = os.path.join(self.window_dir, window_file)

            original = np.load(orig_path, allow_pickle=True)
            windowed = np.load(win_path, allow_pickle=True)

            return original, windowed
        except Exception as e:
            print(f"❌ Error loading {original_file}: {e}")
            return None, None

    def analyze_single_file(self, original_file, window_file, detailed=True):
        """Analyze a single file pair"""
        print(f"\n{'=' * 60}")
        print(f"🔍 ANALYZING: {original_file}")
        print(f"{'=' * 60}")

        original, windowed = self.load_data(original_file, window_file)
        if original is None or windowed is None:
            return None

        # Basic info
        windows = windowed['windows']
        window_starts = windowed['window_start_indices']

        print(f"📊 BASIC STATISTICS:")
        print(f"   Original timesteps: {windowed['total_timesteps']}")
        print(f"   Window size: {windowed['window_size']}")
        print(f"   Stride: {windowed['stride']}")
        print(f"   Number of windows: {windowed['n_windows']}")
        print(f"   Windows shape: {windows.shape}")
        print(f"   Features per window: {windows.shape[2]}")

        # Coverage analysis
        total_timesteps = windowed['total_timesteps']
        window_size = windowed['window_size']
        stride = windowed['stride']

        coverage_end = window_starts[-1] + window_size
        coverage_percent = (coverage_end / total_timesteps) * 100
        overlap_percent = ((window_size - stride) / window_size) * 100

        print(f"   Data coverage: {coverage_percent:.1f}% ({coverage_end}/{total_timesteps} timesteps)")
        print(f"   Window overlap: {overlap_percent:.1f}%")

        # Value statistics
        print(f"\n📈 VALUE STATISTICS:")
        print(f"   Min value: {np.min(windows):.2e}")
        print(f"   Max value: {np.max(windows):.2e}")
        print(f"   Mean: {np.mean(windows):.2e}")
        print(f"   Std: {np.std(windows):.2e}")
        print(f"   NaN count: {np.isnan(windows).sum()}")
        print(f"   Inf count: {np.isinf(windows).sum()}")

        if detailed:
            self.plot_detailed_analysis(original, windowed, original_file)

        return {
            'original_file': original_file,
            'window_file': window_file,
            'original_timesteps': windowed['total_timesteps'],
            'n_windows': windowed['n_windows'],
            'window_size': windowed['window_size'],
            'stride': windowed['stride'],
            'coverage_percent': coverage_percent,
            'overlap_percent': overlap_percent,
            'value_range': [np.min(windows), np.max(windows)],
            'nan_count': np.isnan(windows).sum(),
            'inf_count': np.isinf(windows).sum()
        }

    def plot_detailed_analysis(self, original, windowed, filename):
        """Create detailed plots for a single file"""
        windows = windowed['windows']
        window_starts = windowed['window_start_indices']

        fig = plt.figure(figsize=(20, 16))
        fig.suptitle(f'Detailed Analysis: {filename}', fontsize=16, fontweight='bold')

        # 1. Original vs Windowed Data Coverage
        ax1 = plt.subplot(4, 3, 1)
        timesteps = np.arange(windowed['total_timesteps'])
        coverage = np.zeros(windowed['total_timesteps'])

        # Mark which timesteps are covered by windows
        for i, start in enumerate(window_starts):
            end = start + windowed['window_size']
            coverage[start:end] += 1

        plt.plot(timesteps, coverage, 'b-', linewidth=2, label='Coverage count')
        plt.axhline(y=1, color='r', linestyle='--', alpha=0.7, label='Single coverage')
        plt.title('Timestep Coverage by Windows')
        plt.xlabel('Timestep')
        plt.ylabel('Times covered')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 2. Window Start Positions
        ax2 = plt.subplot(4, 3, 2)
        plt.plot(window_starts, 'o-', markersize=4, linewidth=1)
        plt.title('Window Start Positions')
        plt.xlabel('Window Index')
        plt.ylabel('Start Timestep')
        plt.grid(True, alpha=0.3)

        # 3. Feature Value Distributions
        ax3 = plt.subplot(4, 3, 3)
        # Sample some windows for distribution
        sample_size = min(100, len(windows))
        sample_indices = np.random.choice(len(windows), sample_size, replace=False)
        sample_windows = windows[sample_indices]

        # Flatten and plot distribution
        flat_values = sample_windows.flatten()
        plt.hist(flat_values, bins=50, alpha=0.7, edgecolor='black')
        plt.title('Distribution of All Feature Values')
        plt.xlabel('Value')
        plt.ylabel('Frequency')
        plt.yscale('log')
        plt.grid(True, alpha=0.3)

        # 4. Feature-wise Statistics
        ax4 = plt.subplot(4, 3, 4)
        feature_means = np.mean(windows, axis=(0, 1))
        feature_stds = np.std(windows, axis=(0, 1))

        x_pos = np.arange(len(self.feature_names))
        plt.bar(x_pos, feature_means, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Mean Value per Feature')
        plt.xlabel('Feature')
        plt.ylabel('Mean Value')
        plt.xticks(x_pos, self.feature_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)

        # 5. Feature Standard Deviations
        ax5 = plt.subplot(4, 3, 5)
        plt.bar(x_pos, feature_stds, alpha=0.7, color='lightcoral', edgecolor='black')
        plt.title('Standard Deviation per Feature')
        plt.xlabel('Feature')
        plt.ylabel('Std Dev')
        plt.xticks(x_pos, self.feature_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)

        # 6. Sample Window Visualization
        ax6 = plt.subplot(4, 3, 6)
        if len(windows) > 0:
            # Show first window
            sample_window = windows[0]  # First window
            im = plt.imshow(sample_window.T, aspect='auto', cmap='viridis')
            plt.title('Sample Window (First Window)')
            plt.xlabel('Time in Window')
            plt.ylabel('Feature')
            plt.yticks(range(len(self.feature_names)), self.feature_names)
            plt.colorbar(im, shrink=0.6)

        # 7. Window-to-Window Similarity
        ax7 = plt.subplot(4, 3, 7)
        if len(windows) > 1:
            # Calculate correlation between consecutive windows
            similarities = []
            for i in range(min(50, len(windows) - 1)):  # Sample first 50 windows
                corr = np.corrcoef(windows[i].flatten(), windows[i + 1].flatten())[0, 1]
                similarities.append(corr)

            plt.plot(similarities, 'o-', markersize=4, linewidth=1)
            plt.title('Window-to-Window Similarity')
            plt.xlabel('Window Pair Index')
            plt.ylabel('Correlation')
            plt.grid(True, alpha=0.3)
            plt.ylim(-1, 1)

        # 8. Mask Analysis
        ax8 = plt.subplot(4, 3, 8)
        mask_features = windows[:, :, -3:]  # Last 3 features are masks
        mask_names = ['mask_th1', 'mask_th2', 'mask_blk']

        mask_percentages = []
        for i in range(3):
            mask_data = mask_features[:, :, i]
            valid_percent = (mask_data == 0).sum() / mask_data.size * 100
            mask_percentages.append(valid_percent)

        plt.bar(mask_names, mask_percentages, alpha=0.7, color=['red', 'green', 'blue'])
        plt.title('Data Validity by Mask (%)')
        plt.ylabel('Valid Data (%)')
        plt.ylim(0, 100)
        plt.grid(True, alpha=0.3)

        # 9. Time Series of Sample Features
        ax9 = plt.subplot(4, 3, 9)
        # Show time series of a few features from the first window
        if len(windows) > 0:
            sample_features = [0, 5, 10, 14]  # Sample some features
            for i, feat_idx in enumerate(sample_features):
                plt.plot(windows[0, :, feat_idx],
                         label=self.feature_names[feat_idx],
                         alpha=0.8, linewidth=2)

        plt.title('Time Series in First Window')
        plt.xlabel('Time in Window')
        plt.ylabel('Value')
        plt.legend()
        plt.grid(True, alpha=0.3)

        # 10. Feature Cross-Correlation Matrix
        ax10 = plt.subplot(4, 3, 10)
        # Calculate correlation matrix for first window
        if len(windows) > 0:
            corr_matrix = np.corrcoef(windows[0].T)
            im = plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
            plt.title('Feature Cross-Correlation (First Window)')
            plt.xlabel('Feature')
            plt.ylabel('Feature')
            plt.colorbar(im, shrink=0.6)

        # 11. Window Evolution Over Time
        ax11 = plt.subplot(4, 3, 11)
        if len(windows) > 10:
            # Show how mean values change across windows
            window_means = np.mean(windows, axis=1)  # Mean across time for each window
            feature_evolution = np.mean(window_means, axis=1)  # Mean across features

            plt.plot(feature_evolution, 'o-', markersize=4, linewidth=1)
            plt.title('Overall Signal Evolution Across Windows')
            plt.xlabel('Window Index')
            plt.ylabel('Mean Value')
            plt.grid(True, alpha=0.3)

        # 12. Data Quality Assessment
        ax12 = plt.subplot(4, 3, 12)
        # Count invalid values per window
        invalid_counts = []
        for i in range(len(windows)):
            window_data = windows[i]
            invalid = np.isnan(window_data).sum() + np.isinf(window_data).sum()
            invalid_counts.append(invalid)

        plt.plot(invalid_counts, 'ro-', markersize=4, linewidth=1)
        plt.title('Invalid Values per Window')
        plt.xlabel('Window Index')
        plt.ylabel('Count of NaN/Inf')
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save the plot
        plot_filename = f"analysis_{filename.replace('.npz', '')}.png"
        plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
        print(f"📊 Saved detailed plot: {plot_filename}")
        plt.show()

    def create_summary_report(self, file_stats):
        """Create a comprehensive summary report"""
        print(f"\n{'=' * 80}")
        print(f"📋 COMPREHENSIVE SUMMARY REPORT")
        print(f"{'=' * 80}")

        if not file_stats:
            print("❌ No files were successfully analyzed!")
            return

        # Overall statistics
        total_files = len(file_stats)
        total_windows = sum(stat['n_windows'] for stat in file_stats)
        total_timesteps = sum(stat['original_timesteps'] for stat in file_stats)

        print(f"📊 OVERALL STATISTICS:")
        print(f"   Files processed: {total_files}")
        print(f"   Total original timesteps: {total_timesteps:,}")
        print(f"   Total windows created: {total_windows:,}")
        print(f"   Average windows per file: {total_windows / total_files:.1f}")
        print(f"   Data compression ratio: {total_windows * 1024 / total_timesteps:.2f}x")

        # Window size statistics
        window_sizes = [stat['window_size'] for stat in file_stats]
        strides = [stat['stride'] for stat in file_stats]

        print(f"\n🔧 WINDOW PARAMETERS:")
        print(f"   Window size: {window_sizes[0]} (consistent across all files)")
        print(f"   Stride: {strides[0]} (consistent across all files)")
        print(f"   Overlap percentage: {file_stats[0]['overlap_percent']:.1f}%")

        # Coverage statistics
        coverages = [stat['coverage_percent'] for stat in file_stats]
        print(f"\n📈 COVERAGE ANALYSIS:")
        print(f"   Average coverage: {np.mean(coverages):.1f}%")
        print(f"   Coverage range: {np.min(coverages):.1f}% - {np.max(coverages):.1f}%")

        # Data quality
        total_nans = sum(stat['nan_count'] for stat in file_stats)
        total_infs = sum(stat['inf_count'] for stat in file_stats)

        print(f"\n🔍 DATA QUALITY:")
        print(f"   Total NaN values: {total_nans:,}")
        print(f"   Total Inf values: {total_infs:,}")
        print(
            f"   Files with issues: {sum(1 for stat in file_stats if stat['nan_count'] > 0 or stat['inf_count'] > 0)}")

        # File-by-file summary
        print(f"\n📄 FILE-BY-FILE SUMMARY:")
        print(f"{'File':<30} {'Timesteps':<10} {'Windows':<8} {'Coverage':<10} {'Issues':<8}")
        print("-" * 70)

        for stat in file_stats:
            issues = stat['nan_count'] + stat['inf_count']
            issues_str = f"{issues:,}" if issues > 0 else "None"
            print(f"{stat['original_file'][:29]:<30} {stat['original_timesteps']:<10} "
                  f"{stat['n_windows']:<8} {stat['coverage_percent']:.1f}%{'':<6} {issues_str:<8}")

        # Create summary plots
        self.plot_summary_statistics(file_stats)

    def plot_summary_statistics(self, file_stats):
        """Create summary plots across all files"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Summary Statistics Across All Files', fontsize=16, fontweight='bold')

        # Extract data
        filenames = [stat['original_file'].replace('_final_norm.npz', '') for stat in file_stats]
        timesteps = [stat['original_timesteps'] for stat in file_stats]
        n_windows = [stat['n_windows'] for stat in file_stats]
        coverages = [stat['coverage_percent'] for stat in file_stats]
        nan_counts = [stat['nan_count'] for stat in file_stats]
        inf_counts = [stat['inf_count'] for stat in file_stats]

        # 1. Original timesteps per file
        axes[0, 0].bar(range(len(filenames)), timesteps, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Original Timesteps per File')
        axes[0, 0].set_xlabel('File Index')
        axes[0, 0].set_ylabel('Timesteps')
        axes[0, 0].grid(True, alpha=0.3)

        # 2. Windows created per file
        axes[0, 1].bar(range(len(filenames)), n_windows, alpha=0.7, color='lightgreen')
        axes[0, 1].set_title('Windows Created per File')
        axes[0, 1].set_xlabel('File Index')
        axes[0, 1].set_ylabel('Number of Windows')
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Coverage percentage
        axes[0, 2].bar(range(len(filenames)), coverages, alpha=0.7, color='orange')
        axes[0, 2].set_title('Data Coverage per File')
        axes[0, 2].set_xlabel('File Index')
        axes[0, 2].set_ylabel('Coverage (%)')
        axes[0, 2].set_ylim(0, 100)
        axes[0, 2].grid(True, alpha=0.3)

        # 4. Data quality issues
        axes[1, 0].bar(range(len(filenames)), nan_counts, alpha=0.7, color='red', label='NaN')
        axes[1, 0].bar(range(len(filenames)), inf_counts, alpha=0.7, color='darkred',
                       bottom=nan_counts, label='Inf')
        axes[1, 0].set_title('Data Quality Issues per File')
        axes[1, 0].set_xlabel('File Index')
        axes[1, 0].set_ylabel('Count')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 5. Timesteps vs Windows relationship
        axes[1, 1].scatter(timesteps, n_windows, alpha=0.7, s=60, color='purple')
        axes[1, 1].set_title('Timesteps vs Windows Created')
        axes[1, 1].set_xlabel('Original Timesteps')
        axes[1, 1].set_ylabel('Windows Created')
        axes[1, 1].grid(True, alpha=0.3)

        # Add trend line
        if len(timesteps) > 1:
            z = np.polyfit(timesteps, n_windows, 1)
            p = np.poly1d(z)
            axes[1, 1].plot(timesteps, p(timesteps), "r--", alpha=0.8)

        # 6. Distribution of windows per file
        axes[1, 2].hist(n_windows, bins=min(10, len(n_windows)), alpha=0.7, color='cyan', edgecolor='black')
        axes[1, 2].set_title('Distribution of Windows per File')
        axes[1, 2].set_xlabel('Number of Windows')
        axes[1, 2].set_ylabel('Frequency')
        axes[1, 2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('summary_statistics.png', dpi=300, bbox_inches='tight')
        print(f"📊 Saved summary plot: summary_statistics.png")
        plt.show()

    def run_complete_analysis(self, max_detailed_files=3):
        """Run complete analysis on all files"""
        print("🚀 Starting Complete Window Analysis...")
        print(f"   Looking for files in: {self.original_dir} → {self.window_dir}")

        file_pairs = self.get_file_pairs()
        if not file_pairs:
            print("❌ No matching file pairs found!")
            return

        print(f"✅ Found {len(file_pairs)} file pairs to analyze")

        all_stats = []
        for i, (orig_file, win_file) in enumerate(file_pairs):
            # Only do detailed analysis for first few files
            detailed = i < max_detailed_files
            stats = self.analyze_single_file(orig_file, win_file, detailed=detailed)
            if stats:
                all_stats.append(stats)

        # Create summary report
        self.create_summary_report(all_stats)

        print(f"\n✅ Analysis complete! Processed {len(all_stats)} files.")
        print(f"📊 Check the generated plots and summary statistics above.")


# ===== USAGE =====
def main():
    """Main function to run the analysis"""
    print("🔍 Window Data Analysis Tool")
    print("=" * 50)

    # Initialize analyzer
    analyzer = WindowAnalyzer()

    # Run complete analysis
    analyzer.run_complete_analysis(max_detailed_files=3)

    print("\n🎉 Analysis complete!")
    print("📁 Check the generated PNG files for detailed visualizations.")


if __name__ == "__main__":
    main()