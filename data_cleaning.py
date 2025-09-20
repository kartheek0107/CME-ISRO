import numpy as np
import os
from tqdm import tqdm
import warnings


class SafeDataPreprocessor:
    def __init__(self, input_dir, output_dir, target_class=0):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.target_class = target_class
        self.stats = {
            'total_files': 0,
            'valid_files': 0,
            'total_windows': 0,
            'valid_windows': 0,
            'corrupted_files': [],
            'empty_files': []
        }

    def validate_array(self, data, filename="unknown", context="data"):
        """Comprehensive array validation"""
        if data is None or data.size == 0:
            print(f"❌ {filename}: Empty {context}")
            return False, "empty"

        # Count NaN/Inf values
        nan_count = np.isnan(data).sum()
        inf_count = np.isinf(data).sum()
        total_elements = data.size

        # Check for excessive NaN/Inf (more than 50% is problematic)
        if nan_count > total_elements * 0.5:
            print(
                f"❌ {filename}: Too many NaN values in {context} ({nan_count}/{total_elements} = {100 * nan_count / total_elements:.1f}%)")
            return False, "excessive_nan"

        if inf_count > total_elements * 0.1:
            print(f"❌ {filename}: Too many Inf values in {context} ({inf_count}/{total_elements})")
            return False, "excessive_inf"

        # Report but don't fail for moderate NaN values
        if nan_count > 0:
            print(
                f"⚠️ {filename}: {nan_count}/{total_elements} NaN values in {context} ({100 * nan_count / total_elements:.1f}%) - will be cleaned")

        if inf_count > 0:
            print(f"⚠️ {filename}: {inf_count} Inf values in {context} - will be cleaned")

        # Check for reasonable value ranges (adjust based on your data type)
        finite_data = data[np.isfinite(data)]
        if finite_data.size > 0 and np.abs(finite_data).max() > 1e6:
            print(f"⚠️ {filename}: Very large values in {context} (max: {np.abs(finite_data).max()})")

        # Check data type
        if not np.issubdtype(data.dtype, np.floating) and not np.issubdtype(data.dtype, np.integer):
            print(f"⚠️ {filename}: Unexpected data type: {data.dtype}")

        return True, "valid_with_cleanup_needed"

    def safe_load_file(self, filepath):
        """Safely load and validate a single .npz file"""
        filename = os.path.basename(filepath)
        self.stats['total_files'] += 1

        try:
            # Load file
            with np.load(filepath, allow_pickle=True) as data:
                if 'windows' not in data or 'labels' not in data:
                    print(f"❌ {filename}: Missing 'windows' or 'labels' keys")
                    self.stats['corrupted_files'].append(filename)
                    return None, None

                windows = data['windows']
                labels = data['labels']

                # Validate shapes match
                if len(windows) != len(labels):
                    print(f"❌ {filename}: Shape mismatch - windows: {len(windows)}, labels: {len(labels)}")
                    self.stats['corrupted_files'].append(filename)
                    return None, None

                # Validate windows array
                valid, reason = self.validate_array(windows, filename, "windows")
                if not valid:
                    self.stats['corrupted_files'].append(f"{filename} ({reason})")
                    return None, None

                # Validate labels array
                valid, reason = self.validate_array(labels, filename, "labels")
                if not valid:
                    self.stats['corrupted_files'].append(f"{filename} ({reason})")
                    return None, None

                print(f"✅ {filename}: {len(windows)} windows loaded successfully")
                self.stats['valid_files'] += 1
                return windows, labels

        except Exception as e:
            print(f"❌ {filename}: Load error - {str(e)}")
            self.stats['corrupted_files'].append(f"{filename} (load_error)")
            return None, None

    def extract_target_windows(self, windows, labels):
        """Extract windows for target class with validation and NaN cleaning"""
        if windows is None or labels is None:
            return None

        # Note: Your data has shape (samples, time, channels) but we need (samples, channels, time)
        # Let's check and transpose if needed
        print(f"   Original windows shape: {windows.shape}")
        if len(windows.shape) == 3 and windows.shape[2] < windows.shape[1]:
            # Shape is (samples, time, channels) - need to transpose to (samples, channels, time)
            windows = np.transpose(windows, (0, 2, 1))
            print(f"   Transposed to: {windows.shape}")

        # Find target class indices
        target_indices = np.where(labels == self.target_class)[0]

        if len(target_indices) == 0:
            return None

        target_windows = windows[target_indices]

        # Clean NaN and Inf values BEFORE validation
        print(f"   Cleaning NaN/Inf values...")
        original_nan_count = np.isnan(target_windows).sum()
        original_inf_count = np.isinf(target_windows).sum()

        # Replace NaN and Inf with zeros (you could also use interpolation or other methods)
        target_windows_clean = np.nan_to_num(target_windows, nan=0.0, posinf=0.0, neginf=0.0)

        if original_nan_count > 0 or original_inf_count > 0:
            print(f"   Cleaned {original_nan_count} NaN and {original_inf_count} Inf values")

        # Final validation of cleaned windows
        valid, reason = self.validate_array(target_windows_clean, context=f"target_class_{self.target_class}_windows")
        if not valid:
            return None

        return target_windows_clean

    def safe_normalize(self, data, method='zscore'):
        """Safe normalization with multiple fallback options"""
        print(f"\n🔧 Normalizing data using {method} method...")

        # Input validation
        if data is None or data.size == 0:
            raise ValueError("Cannot normalize empty data")

        # Remove any existing NaN/Inf
        data_clean = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)

        if method == 'zscore':
            # Z-score normalization
            mean_val = np.mean(data_clean)
            std_val = np.std(data_clean)

            if std_val == 0 or np.isclose(std_val, 0, atol=1e-8):
                print(f"⚠️ Standard deviation too small ({std_val}), using min-max normalization instead")
                method = 'minmax'
            else:
                normalized = (data_clean - mean_val) / std_val

        if method == 'minmax':
            # Min-max normalization to [0, 1]
            min_val = np.min(data_clean)
            max_val = np.max(data_clean)

            if np.isclose(max_val, min_val, atol=1e-8):
                print(f"⚠️ All values identical ({min_val}), setting to zeros")
                normalized = np.zeros_like(data_clean)
            else:
                normalized = (data_clean - min_val) / (max_val - min_val)

        # Final safety check
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0)

        # Validation
        if np.isnan(normalized).any() or np.isinf(normalized).any():
            raise ValueError("Normalization produced NaN or Inf values")

        print(f"✅ Normalization complete:")
        print(f"   Mean: {np.mean(normalized):.6f}, Std: {np.std(normalized):.6f}")
        print(f"   Min: {np.min(normalized):.6f}, Max: {np.max(normalized):.6f}")

        return normalized

    def process_all_files(self, normalize=True):
        """Process all files in input directory"""
        print(f"🚀 Starting safe preprocessing...")
        print(f"   Input: {self.input_dir}")
        print(f"   Target class: {self.target_class}")
        print(f"   Normalize: {normalize}")

        all_windows = []
        npz_files = [f for f in os.listdir(self.input_dir) if f.endswith('.npz')]

        print(f"\n📁 Found {len(npz_files)} .npz files")

        for filename in tqdm(npz_files, desc="Processing files"):
            filepath = os.path.join(self.input_dir, filename)

            # Load and validate
            windows, labels = self.safe_load_file(filepath)
            if windows is None:
                continue

            # Extract target windows
            target_windows = self.extract_target_windows(windows, labels)
            if target_windows is None:
                self.stats['empty_files'].append(filename)
                continue

            all_windows.append(target_windows)
            self.stats['total_windows'] += len(target_windows)
            self.stats['valid_windows'] += len(target_windows)

        if not all_windows:
            raise ValueError("No valid data found!")

        # Combine all data
        print(f"\n🔗 Combining data from {len(all_windows)} valid files...")
        combined_data = np.concatenate(all_windows, axis=0)
        print(f"   Combined shape: {combined_data.shape}")

        # Final validation
        valid, reason = self.validate_array(combined_data, "combined_data")
        if not valid:
            raise ValueError(f"Combined data validation failed: {reason}")

        # Normalize if requested
        if normalize:
            combined_data = self.safe_normalize(combined_data)

        # Save processed data
        os.makedirs(self.output_dir, exist_ok=True)
        output_file = os.path.join(self.output_dir, 'preprocessed_quiet_windows.npz')

        np.savez_compressed(
            output_file,
            data=combined_data,
            stats=self.stats,
            shape_info={
                'n_samples': combined_data.shape[0],
                'n_channels': combined_data.shape[1],
                'n_timepoints': combined_data.shape[2]
            }
        )

        print(f"\n💾 Saved to: {output_file}")
        self.print_summary()

        return combined_data

    def print_summary(self):
        """Print processing summary"""
        print(f"\n📊 PREPROCESSING SUMMARY:")
        print(f"   Files processed: {self.stats['valid_files']}/{self.stats['total_files']}")
        print(f"   Windows extracted: {self.stats['valid_windows']}")
        print(f"   Success rate: {100 * self.stats['valid_files'] / max(1, self.stats['total_files']):.1f}%")

        if self.stats['corrupted_files']:
            print(f"\n❌ Corrupted files ({len(self.stats['corrupted_files'])}):")
            for f in self.stats['corrupted_files'][:5]:  # Show first 5
                print(f"   - {f}")
            if len(self.stats['corrupted_files']) > 5:
                print(f"   ... and {len(self.stats['corrupted_files']) - 5} more")

        if self.stats['empty_files']:
            print(f"\n⚪ Empty files ({len(self.stats['empty_files'])}):")
            for f in self.stats['empty_files'][:5]:  # Show first 5
                print(f"   - {f}")


# Usage:
if __name__ == "__main__":
    # Configure paths
    input_dir = "labelled_windows_multiclass"
    output_dir = "preprocessed_data"

    # Initialize preprocessor
    preprocessor = SafeDataPreprocessor(
        input_dir=input_dir,
        output_dir=output_dir,
        target_class=0  # quiet windows
    )

    # Process data
    try:
        processed_data = preprocessor.process_all_files(normalize=True)
        print(f"\n🎉 SUCCESS! Processed {processed_data.shape[0]} quiet windows")
        print(f"   Shape: {processed_data.shape}")
        print(f"   Data type: {processed_data.dtype}")
        print(f"   No NaN values: {not np.isnan(processed_data).any()}")
        print(f"   No Inf values: {not np.isinf(processed_data).any()}")

    except Exception as e:
        print(f"💥 PREPROCESSING FAILED: {str(e)}")
        import traceback

        traceback.print_exc()