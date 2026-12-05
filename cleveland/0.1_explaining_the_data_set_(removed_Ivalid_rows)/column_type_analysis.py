
import pandas as pd
from pathlib import Path
from datetime import datetime

# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland_cleaned.csv"

REPORT_DIR = BASE_DIR / "column_type_analysis.py_reports"

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Statistical types based on dataset documentation
COLUMN_TYPES = {
    "age": "Numerical - Continuous",
    "sex": "Categorical - Nominal",
    "cp": "Categorical - Nominal",
    "trestbps": "Numerical - Continuous",
    "chol": "Numerical - Continuous",
    "fbs": "Categorical - Nominal",
    "restecg": "Categorical - Nominal",
    "thalach": "Numerical - Continuous",
    "exang": "Categorical - Nominal",
    "oldpeak": "Numerical - Continuous",
    "slope": "Categorical - Ordinal",
    "ca": "Numerical - Discrete",
    "thal": "Categorical - Nominal",
    "num": "Categorical - Ordinal (Target)"
}


# ==========================================
# 2. Read dataset
# ==========================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Dataset not found: {INPUT_FILE}")

df = pd.read_csv(
    INPUT_FILE,
    header=None,
    names=COLUMN_NAMES
)

print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")


# ==========================================
# 3. Analyze column types
# ==========================================

column_results = []

for column in df.columns:

    series = df[column]

    # Basic information
    dtype = str(series.dtype)
    unique_count = series.nunique()
    missing_count = series.isna().sum()

    # Statistical type from dataset documentation
    statistical_type = COLUMN_TYPES[column]

    # Numerical statistics
    minimum = series.min()
    maximum = series.max()
    mean = series.mean()
    median = series.median()
    std = series.std()

    column_results.append({
        "Column": column,
        "Python Data Type": dtype,
        "Statistical Type": statistical_type,
        "Unique Values": unique_count,
        "Missing Values": missing_count,
        "Minimum": minimum,
        "Maximum": maximum,
        "Mean": mean,
        "Median": median,
        "Standard Deviation": std
    })


# ==========================================
# 4. Create results DataFrame
# ==========================================

column_report = pd.DataFrame(column_results)


# ==========================================
# 5. Create report directory
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 6. Save column analysis report
# ==========================================

COLUMN_REPORT_FILE = REPORT_DIR / "column_type_report.csv"

column_report.to_csv(
    COLUMN_REPORT_FILE,
    index=False
)


# ==========================================
# 7. Save frequency distributions
# ==========================================

FREQUENCY_FILE = REPORT_DIR / "categorical_frequency_report.txt"

with open(FREQUENCY_FILE, "w", encoding="utf-8") as file:

    file.write("CATEGORICAL COLUMN FREQUENCY REPORT\n")
    file.write("=" * 60 + "\n\n")

    for column in df.columns:

        if COLUMN_TYPES[column].startswith("Categorical"):

            file.write(f"Column: {column}\n")
            file.write("-" * 40 + "\n")

            frequencies = df[column].value_counts().sort_index()

            for value, count in frequencies.items():

                percentage = count / len(df) * 100

                file.write(
                    f"Value: {value} | "
                    f"Count: {count} | "
                    f"Percentage: {percentage:.2f}%\n"
                )

            file.write("\n")


# ==========================================
# 8. Save text summary
# ==========================================

SUMMARY_FILE = REPORT_DIR / "column_type_summary.txt"

with open(SUMMARY_FILE, "w", encoding="utf-8") as file:

    file.write("COLUMN TYPE ANALYSIS REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(f"Analysis date: {datetime.now()}\n")
    file.write(f"Number of rows: {len(df)}\n")
    file.write(f"Number of columns: {len(df.columns)}\n\n")

    file.write("COLUMN INFORMATION\n")
    file.write("-" * 60 + "\n")

    file.write(column_report.to_string(index=False))

    file.write("\n\nSTATISTICAL TYPE DEFINITIONS\n")
    file.write("-" * 60 + "\n")

    file.write(
        "Numerical - Continuous: Quantitative measurements.\n"
    )
    file.write(
        "Numerical - Discrete: Countable numerical values.\n"
    )
    file.write(
        "Categorical - Nominal: Categories without an inherent order.\n"
    )
    file.write(
        "Categorical - Ordinal: Categories with an inherent order.\n"
    )


# ==========================================
# 9. Display results
# ==========================================

print("\nCOLUMN TYPE ANALYSIS")
print("=" * 90)

print(column_report.to_string(index=False))

print("\nReports saved successfully:")
print(f"Column report: {COLUMN_REPORT_FILE}")
print(f"Frequency report: {FREQUENCY_FILE}")
print(f"Summary report: {SUMMARY_FILE}")

print("\nAnalysis completed successfully.")
