import os
from pathlib import Path
from datetime import datetime, timedelta

# === CONFIG ===
input_dir = Path("DATA")  # <-- folder with your .cdf files
start_date = datetime(2024, 8, 1)
end_date   = datetime(2025, 6, 30)

# === REQUIRED HEAD TYPES ===
expected_heads = ['TH1', 'TH2', 'BLK']

print("🔍 Scanning for missing TH1/TH2/BLK CDF files...\n")
missing_log = []

current = start_date
while current <= end_date:
    date_str = current.strftime("%Y%m%d")
    found = {head: False for head in expected_heads}

    for file in input_dir.glob(f"*{date_str}*.cdf"):
        for head in expected_heads:
            if f"_{head}_" in file.name:
                found[head] = True

    if not all(found.values()):
        missing = [head for head, ok in found.items() if not ok]
        print(f"❌ {date_str} → Missing: {', '.join(missing)}")
        missing_log.append((date_str, missing))

    current += timedelta(days=1)

# === Summary ===
print(f"\n📋 Done. Total days with missing files: {len(missing_log)}")
if missing_log:
    print("Example:")
    for date_str, missing in missing_log[:5]:
        print(f"  {date_str} → {missing}")
