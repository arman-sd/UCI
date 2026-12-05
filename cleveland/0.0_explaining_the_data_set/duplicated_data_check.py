
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland.csv"

REPORT_DIR = BASE_DIR / "duplicated_data_check.py_reports"

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]


# ==========================================
# 2. Read dataset
# ==========================================

df = pd.read_csv(
    INPUT_FILE,
    header=None,
    names=COLUMN_NAMES,
    dtype="string",
    keep_default_na=False
)

print(f"Dataset loaded: {len(df)} rows")


# ==========================================
# 3. Check duplicated rows
# ==========================================

# Identify all rows that have appeared before
duplicate_mask = df.duplicated(keep="first")

# Extract duplicate rows
duplicates = df[duplicate_mask].copy()

# Convert zero-based indices to actual CSV row numbers
duplicates.insert(
    0,
    "Original CSV Row Number",
    duplicates.index + 1
)

total_rows = len(df)
duplicate_count = int(duplicate_mask.sum())
unique_count = total_rows - duplicate_count

# Check whether the dataset contains duplicates
has_duplicates = duplicate_count > 0


# ==========================================
# 4. Create report directory
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 5. Save duplicate rows
# ==========================================

DUPLICATE_REPORT = REPORT_DIR / "duplicate_rows.csv"
SUMMARY_REPORT = REPORT_DIR / "duplicate_check_summary.txt"

duplicates.to_csv(DUPLICATE_REPORT, index=False)


# ==========================================
# 6. Save summary report
# ==========================================

with open(SUMMARY_REPORT, "w", encoding="utf-8") as file:

    file.write("DUPLICATE DATA CHECK REPORT\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(
        f"Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    file.write(f"Total rows: {total_rows}\n")
    file.write(f"Unique rows: {unique_count}\n")
    file.write(f"Duplicate rows: {duplicate_count}\n")

    file.write(
        f"Duplicate percentage: "
        f"{(duplicate_count / total_rows * 100) if total_rows else 0:.2f}%\n\n"
    )

    file.write(
        f"Duplicates found: {'Yes' if has_duplicates else 'No'}\n"
    )

    file.write("\nDUPLICATE DETECTION CRITERIA\n")
    file.write("-" * 50 + "\n")
    file.write(
        "A row is considered duplicated if all its column values "
        "match a previous row.\n"
    )
    file.write(
        "The first occurrence of each row is considered the original "
        "and is not counted as a duplicate.\n"
    )


# ==========================================
# 7. Display results
# ==========================================

print("\nDUPLICATE CHECK RESULTS")
print("=" * 40)

print(f"Total rows: {total_rows}")
print(f"Unique rows: {unique_count}")
print(f"Duplicate rows: {duplicate_count}")

if has_duplicates:
    print("\nDuplicate rows:")
    print(duplicates.to_string(index=False))
else:
    print("\nNo duplicated rows found.")

print("\nReports saved successfully:")
print(DUPLICATE_REPORT)
print(SUMMARY_REPORT)
