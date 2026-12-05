
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland.csv"

OUTPUT_DIR = BASE_DIR / "remove_invalid_rows.py_reports"

OUTPUT_FILE = OUTPUT_DIR / "processed.cleveland_cleaned.csv"

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]


# ==========================================
# 2. Read original dataset
# ==========================================

df = pd.read_csv(
    INPUT_FILE,
    header=None,
    names=COLUMN_NAMES,
    dtype="string",
    keep_default_na=False
)

print(f"Original dataset: {len(df)} rows")


# ==========================================
# 3. Identify invalid cells
# ==========================================

numeric_df = df.apply(
    lambda column: pd.to_numeric(
        column.str.strip(),
        errors="coerce"
    )
)

missing_mask = df.apply(
    lambda column: column.str.strip().eq("")
)

non_numeric_mask = numeric_df.isna() & ~missing_mask

negative_mask = numeric_df.lt(0)

invalid_mask = (
    missing_mask |
    non_numeric_mask |
    negative_mask
)


# ==========================================
# 4. Remove rows containing invalid cells
# ==========================================

invalid_rows_mask = invalid_mask.any(axis=1)

cleaned_df = df.loc[~invalid_rows_mask].copy()

removed_rows = int(invalid_rows_mask.sum())
remaining_rows = len(cleaned_df)


# ==========================================
# 5. Create output directory
# ==========================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 6. Save cleaned dataset
# ==========================================

cleaned_df.to_csv(
    OUTPUT_FILE,
    index=False,
    header=False
)


# ==========================================
# 7. Save cleaning report
# ==========================================

REPORT_FILE = OUTPUT_DIR / "cleaning_summary.txt"

with open(REPORT_FILE, "w", encoding="utf-8") as file:

    file.write("INVALID ROW REMOVAL REPORT\n")
    file.write("=" * 50 + "\n\n")

    file.write(f"Original dataset: {INPUT_FILE.name}\n")
    file.write(f"Output dataset: {OUTPUT_FILE.name}\n")
    file.write(
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    file.write(f"Original rows: {len(df)}\n")
    file.write(f"Removed rows: {removed_rows}\n")
    file.write(f"Remaining rows: {remaining_rows}\n")

    removal_percentage = (
        removed_rows / len(df) * 100 if len(df) else 0
    )

    file.write(
        f"Removal percentage: {removal_percentage:.2f}%\n\n"
    )

    file.write("REMOVAL CRITERIA\n")
    file.write("-" * 50 + "\n")

    file.write("1. Negative numerical values.\n")
    file.write("2. Non-numerical values.\n")
    file.write("3. Missing values.\n")
    file.write(
        "4. A row is removed if at least one cell is invalid.\n"
    )


# ==========================================
# 8. Display results
# ==========================================

print("\nCLEANING RESULTS")
print("=" * 40)

print(f"Original rows: {len(df)}")
print(f"Removed rows: {removed_rows}")
print(f"Remaining rows: {remaining_rows}")

print(f"\nCleaned dataset saved to:\n{OUTPUT_FILE.resolve()}")
print(f"\nCleaning report saved to:\n{REPORT_FILE.resolve()}")

print("\nCleaning completed successfully.")
