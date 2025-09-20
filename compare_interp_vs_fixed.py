import numpy as np
from pathlib import Path

def compare_shapes(original_file, fixed_file):
    orig = np.load(original_file, allow_pickle=True)
    fixed = np.load(fixed_file, allow_pickle=True)

    print(f"\n📁 Comparing: {original_file.name}")
    print("=" * 60)

    categories = ['blk_', 'th1_', 'th2_']
    for prefix in categories:
        print(f"\n📦 {prefix.upper()} variables:")
        for key in orig.files:
            if key.startswith(prefix) and not key.endswith("_mask"):
                o_shape = orig[key].shape
                f_shape = fixed.get(key, np.array([])).shape
                delta = f_shape[0] - o_shape[0]
                note = (
                    f"🟢 Restored {abs(delta)} rows"
                    if delta > 0 else
                    f"🔴 Dropped {abs(delta)} rows"
                    if delta < 0 else "✅ No change"
                )
                print(f"  {key:30} | Orig: {o_shape[0]:5d} | Fixed: {f_shape[0]:5d} | {note}")

def batch_compare(original_dir, fixed_dir):
    original_dir = Path(original_dir)
    fixed_dir = Path(fixed_dir)

    orig_files = sorted(original_dir.glob("*_interp.npz"))
    fixed_files = sorted(fixed_dir.glob("*_interp_fixed.npz"))

    pairs = [(f, fixed_dir / f.name.replace("_interp.npz", "_interp_fixed.npz")) for f in orig_files]

    for orig_path, fixed_path in pairs[:5]:  # limit to first 5 for now
        if fixed_path.exists():
            compare_shapes(orig_path, fixed_path)
        else:
            print(f"❌ Missing fixed version for {orig_path.name}")

if __name__ == "__main__":
    batch_compare("interpD", "interpFixedD")
