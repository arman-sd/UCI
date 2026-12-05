
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland_cleaned.csv"

REPORT_DIR = BASE_DIR / "numerical_distribution_analysis.py_reports"

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Continuous numerical columns
NUMERICAL_COLUMNS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak"
]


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

print(f"Dataset loaded: {len(df)} rows")


# ==========================================
# 3. Create main report directory
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

all_statistics = []


# ==========================================
# 4. Analyze each numerical column
# ==========================================

for column in NUMERICAL_COLUMNS:

    print(f"\nAnalyzing column: {column}")

    # Convert column to numerical values
    series = pd.to_numeric(df[column], errors="coerce").dropna()

    if series.empty:
        print(f"Skipping {column}: no valid numerical values.")
        continue

    # Create a dedicated folder for the column
    COLUMN_DIR = REPORT_DIR / column
    COLUMN_DIR.mkdir(parents=True, exist_ok=True)


    # ======================================
    # 5. Calculate descriptive statistics
    # ======================================

    minimum = series.min()
    maximum = series.max()
    mean = series.mean()
    median = series.median()
    std = series.std()
    variance = series.var()
    skewness = series.skew()
    kurtosis = series.kurt()

    q1 = series.quantile(0.25)
    q2 = series.quantile(0.50)
    q3 = series.quantile(0.75)

    iqr = q3 - q1

    # Potential outlier boundaries
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_mask = (
        (series < lower_bound) |
        (series > upper_bound)
    )

    outlier_count = int(outlier_mask.sum())

    statistics = {
        "Column": column,
        "Count": len(series),
        "Minimum": minimum,
        "Maximum": maximum,
        "Mean": mean,
        "Median": median,
        "Standard Deviation": std,
        "Variance": variance,
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "IQR": iqr,
        "Skewness": skewness,
        "Kurtosis": kurtosis,
        "Potential Outliers": outlier_count
    }

    all_statistics.append(statistics)


    # ======================================
    # 6. Generate histogram
    # ======================================

    plt.figure(figsize=(10, 6))

    plt.hist(
        series,
        bins="auto",
        edgecolor="black",
        alpha=0.75
    )

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        COLUMN_DIR / "histogram.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ======================================
    # 7. Generate box plot
    # ======================================

    plt.figure(figsize=(10, 4))

    plt.boxplot(
        series,
        vert=False,
        patch_artist=True,
        showmeans=True
    )

    plt.title(f"Box Plot of {column}")
    plt.xlabel(column)

    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        COLUMN_DIR / "box_plot.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ======================================
    # 8. Save individual column statistics
    # ======================================

    with open(
        COLUMN_DIR / "statistical_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"STATISTICAL ANALYSIS: {column}\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Dataset: {INPUT_FILE.name}\n")
        file.write(f"Analysis date: {datetime.now()}\n\n")

        file.write("DESCRIPTIVE STATISTICS\n")
        file.write("-" * 50 + "\n")

        for key, value in statistics.items():
            if key != "Column":
                file.write(f"{key}: {value:.4f}\n")

        file.write("\nOUTLIER DETECTION\n")
        file.write("-" * 50 + "\n")

        file.write("Method: 1.5 × IQR rule\n")
        file.write(f"Lower boundary: {lower_bound:.4f}\n")
        file.write(f"Upper boundary: {upper_bound:.4f}\n")
        file.write(f"Potential outliers: {outlier_count}\n")


# ==========================================
# 9. Save overall statistical summary
# ==========================================

if all_statistics:

    summary_df = pd.DataFrame(all_statistics)

    summary_df.to_csv(
        REPORT_DIR / "overall_statistical_summary.csv",
        index=False
    )


# ==========================================
# 10. Save general report
# ==========================================

with open(
    REPORT_DIR / "analysis_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("NUMERICAL DISTRIBUTION ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(f"Total rows: {len(df)}\n")
    file.write(f"Analyzed columns: {len(all_statistics)}\n")
    file.write(f"Analysis date: {datetime.now()}\n\n")

    file.write("ANALYSIS METHODS\n")
    file.write("-" * 60 + "\n")

    file.write("1. Histograms for distribution analysis.\n")
    file.write("2. Box plots for spread and outlier analysis.\n")
    file.write("3. Descriptive statistics for each column.\n")
    file.write("4. Potential outliers identified using the 1.5 × IQR rule.\n\n")

    file.write("ANALYZED COLUMNS\n")
    file.write("-" * 60 + "\n")

    for column in NUMERICAL_COLUMNS:
        file.write(f"- {column}\n")


# ==========================================
# 11. Display results
# ==========================================

print("\nNUMERICAL DISTRIBUTION ANALYSIS")
print("=" * 60)

if all_statistics:
    print(pd.DataFrame(all_statistics).to_string(index=False))
else:
    print("No columns were successfully analyzed.")

print("\nAnalysis completed successfully.")
print(f"Reports saved in:\n{REPORT_DIR.resolve()}")
