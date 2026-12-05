
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. Configuration
# ==========================================

INPUT_FILE = Path(__file__).resolve().parent / "processed.cleveland.csv"

# The original UCI Cleveland dataset has no column headers.
HAS_HEADER = False

COLUMN_NAMES = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "num"
]

# Output files
CSV_REPORT = Path(__file__).resolve().parent / "analayze_dataet.py_reports" / "dataset_analysis_report.csv"
TXT_REPORT = Path(__file__).resolve().parent / "analayze_dataet.py_reports" / "dataset_analysis_report.txt"


# ==========================================
# 2. Read the dataset
# ==========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"File not found: {INPUT_FILE}")


df = pd.read_csv(
    INPUT_FILE,
    header=None,
    names=COLUMN_NAMES,
    dtype="string",
    keep_default_na=False
)

print("Dataset successfully loaded.")
print(f"Number of rows: {len(df)}")
print(f"Number of columns: {len(df.columns)}")


# ==========================================
# 3. Analyze each column
# ==========================================

results = []

for column in df.columns:

    # Original column values
    original = df[column].str.strip()

    # Convert values to numeric.
    # Invalid conversions become NaN.
    numeric = pd.to_numeric(original, errors="coerce")

    # Identify empty cells
    missing_mask = original.eq("")

    # Identify non-numerical, non-empty cells
    non_numeric_mask = numeric.isna() & ~missing_mask

    # Identify negative numerical values
    negative_mask = numeric.notna() & (numeric < 0)

    # Identify valid numerical values (zero or positive)
    valid_mask = numeric.notna() & (numeric >= 0)

    valid_values = numeric[valid_mask]

    # Calculate range
    if len(valid_values) > 0:
        minimum = valid_values.min()
        maximum = valid_values.max()
    else:
        minimum = None
        maximum = None

    # Store results
    results.append({
        "Column": column,
        "Total Cells": len(original),
        "Negative Values": int(negative_mask.sum()),
        "Non-Numerical Values": int(non_numeric_mask.sum()),
        "Missing Values": int(missing_mask.sum()),
        "Valid Numerical Values": int(valid_mask.sum()),
        "Minimum": minimum,
        "Maximum": maximum
    })


# ==========================================
# 4. Create the report
# ==========================================

report = pd.DataFrame(results)

# Save CSV report
report.to_csv(CSV_REPORT, index=False)

# Create a readable text report
with open(TXT_REPORT, "w", encoding="utf-8") as file:

    file.write("DATASET ANALYSIS REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(f"Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    file.write(f"Number of rows: {len(df)}\n")
    file.write(f"Number of columns: {len(df.columns)}\n\n")

    file.write("ANALYSIS CRITERIA\n")
    file.write("-" * 60 + "\n")
    file.write("1. Negative numerical values are excluded.\n")
    file.write("2. Non-numerical values are excluded.\n")
    file.write("3. Empty cells are excluded and counted separately.\n")
    file.write("4. Zero and positive numerical values are considered valid.\n")
    file.write("5. Minimum and maximum are calculated using valid values only.\n\n")

    file.write("COLUMN-BY-COLUMN RESULTS\n")
    file.write("=" * 60 + "\n\n")

    for result in results:

        file.write(f"Column: {result['Column']}\n")
        file.write("-" * 40 + "\n")

        file.write(f"Total cells: {result['Total Cells']}\n")
        file.write(f"Negative values: {result['Negative Values']}\n")
        file.write(f"Non-numerical values: {result['Non-Numerical Values']}\n")
        file.write(f"Missing values: {result['Missing Values']}\n")
        file.write(f"Valid numerical values: {result['Valid Numerical Values']}\n")
        file.write(f"Minimum: {result['Minimum']}\n")
        file.write(f"Maximum: {result['Maximum']}\n\n")

    file.write("=" * 60 + "\n")
    file.write("END OF REPORT\n")


# ==========================================
# 5. Display results
# ==========================================

print("\nANALYSIS RESULTS")
print("=" * 90)

print(report.to_string(index=False))

print("\nAnalysis completed successfully.")
print(f"CSV report saved to: {CSV_REPORT.resolve()}")
print(f"Text report saved to: {TXT_REPORT.resolve()}")
