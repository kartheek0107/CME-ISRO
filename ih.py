import spacepy.pycdf
from pathlib import Path

# Correct path handling for Windows
cdf_file = Path(r"C:\Users\Srinivas\PycharmProjects\PythonProject\DATA\AL1_ASW91_L2_TH1_20241206_UNP_9999_999999_V02.cdf")

# Load the CDF using string path
cdf = spacepy.pycdf.CDF(str(cdf_file))

# Print global attributes
print("📋 Global Attributes:")
for key, val in cdf.attrs.items():
    print(f"{key}: {val}")

# Print variable names
print("\n📦 Variables in file:")
for var in cdf:
    print(f"- {var}")

# Print first 10 values of the first variable
example_var = list(cdf.keys())[0]
print(f"\n📊 First 10 values of variable '{example_var}':")
print(cdf[example_var][:10])

# Close the file
cdf.close()
