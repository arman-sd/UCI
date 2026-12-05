
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland.csv"

REPORT_DIR = BASE_DIR / "invalid_data_check.py_reports"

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
# 3. Identify invalid cells
# ==========================================

# Convert all columns to numeric
numeric_df = df.apply(
    lambda column: pd.to_numeric(column.str.strip(), errors="coerce")
)

# Identify different types of invalid values
missing_mask = df.apply(lambda column: column.str.strip().eq(""))

non_numeric_mask = numeric_df.isna() & ~missing_mask

negative_mask = numeric_df.lt(0)

# Combine all invalid conditions
invalid_mask = (
    missing_mask |
    non_numeric_mask |
    negative_mask
)

# Identify rows containing at least one invalid cell
invalid_rows_mask = invalid_mask.any(axis=1)

invalid_rows = df[invalid_rows_mask].copy()

# Add original CSV row numbers (1-based)
invalid_rows.insert(
    0,
    "Original CSV Row Number",
    invalid_rows.index + 1
)


# ==========================================
# 4. Count invalid cells and rows
# ==========================================

total_rows = len(df)
total_cells = df.size

invalid_row_count = int(invalid_rows_mask.sum())

negative_count = int(negative_mask.sum().sum())
non_numeric_count = int(non_numeric_mask.sum().sum())
missing_count = int(missing_mask.sum().sum())

invalid_cell_count = int(invalid_mask.sum().sum())

valid_row_count = total_rows - invalid_row_count

# Count invalid cells in each column
column_results = pd.DataFrame({
    "Column": df.columns,
    "Negative Values": negative_mask.sum().values,
    "Non-Numerical Values": non_numeric_mask.sum().values,
    "Missing Values": missing_mask.sum().values,
    "Total Invalid Cells": invalid_mask.sum().values
})


# ==========================================
# 5. Create report directory
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 6. Save invalid rows
# ==========================================

invalid_rows.to_csv(
    REPORT_DIR / "invalid_rows.csv",
    index=False
)


# ==========================================
# 7. Save column analysis
# ==========================================

column_results.to_csv(
    REPORT_DIR / "invalid_cells_by_column.csv",
    index=False
)


# ==========================================
# 8. Save summary report
# ==========================================

with open(
    REPORT_DIR / "invalid_data_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("INVALID DATA CHECK REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(
        f"Analysis date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    )

    file.write("GENERAL STATISTICS\n")
    file.write("-" * 60 + "\n")

    file.write(f"Total rows: {total_rows}\n")
    file.write(f"Total cells: {total_cells}\n")
    file.write(f"Rows containing invalid cells: {invalid_row_count}\n")
    file.write(f"Rows without invalid cells: {valid_row_count}\n\n")

    file.write("INVALID CELL STATISTICS\n")
    file.write("-" * 60 + "\n")

    file.write(f"Total invalid cells: {invalid_cell_count}\n")
    file.write(f"Negative values: {negative_count}\n")
    file.write(f"Non-numerical values: {non_numeric_count}\n")
    file.write(f"Missing values: {missing_count}\n\n")

    file.write("INVALID CELLS BY COLUMN\n")
    file.write("-" * 60 + "\n")

    file.write(column_results.to_string(index=False))

    file.write("\n\nINVALID DATA CRITERIA\n")
    file.write("-" * 60 + "\n")

    file.write("1. Negative numerical values are invalid.\n")
    file.write("2. Non-numerical values are invalid.\n")
    file.write("3. Missing values are invalid.\n")
    file.write("4. Zero and positive numerical values are valid.\n")
    file.write("5. A row is extracted if at least one cell is invalid.\n")


# ==========================================
# 9. Display results
# ==========================================

print("\nINVALID DATA CHECK RESULTS")
print("=" * 50)

print(f"Total rows: {total_rows}")
print(f"Total cells: {total_cells}")
print(f"Rows with invalid cells: {invalid_row_count}")
print(f"Rows without invalid cells: {valid_row_count}")

print(f"\nTotal invalid cells: {invalid_cell_count}")
print(f"Negative values: {negative_count}")
print(f"Non-numerical values: {non_numeric_count}")
print(f"Missing values: {missing_count}")

print("\nInvalid cells by column:")
print(column_results.to_string(index=False))

print("\nReports saved in:")
print(REPORT_DIR.resolve())

print("\nAnalysis completed successfully.")
