
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland_cleaned.csv"

REPORT_DIR = BASE_DIR / "categorical_distribution_analysis.py_reports"

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

# Categorical columns
CATEGORICAL_COLUMNS = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal",
    "ca"
]

# Target variable, analyzed separately
TARGET_COLUMN = "num"

# Columns with a meaningful category order
ORDINAL_COLUMNS = ["slope", "num"]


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
# 3. Create report directory
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)

all_statistics = []


# ==========================================
# 4. Analyze categorical columns
# ==========================================

columns_to_analyze = CATEGORICAL_COLUMNS + [TARGET_COLUMN]

for column in columns_to_analyze:

    print(f"\nAnalyzing column: {column}")

    series = df[column].dropna()

    if series.empty:
        print(f"Skipping {column}: no valid values.")
        continue

    # Create dedicated folder
    COLUMN_DIR = REPORT_DIR / column
    COLUMN_DIR.mkdir(parents=True, exist_ok=True)

    # Frequency distribution
    frequencies = series.value_counts()

    # Order categories
    if column in ORDINAL_COLUMNS:
        frequencies = frequencies.sort_index()
    else:
        frequencies = frequencies.sort_index()

    # Calculate percentages
    percentages = frequencies / len(series) * 100

    # Frequency report
    frequency_report = pd.DataFrame({
        "Category": frequencies.index,
        "Frequency": frequencies.values,
        "Percentage": percentages.values
    })

    # Save frequency table
    frequency_report.to_csv(
        COLUMN_DIR / "frequency_distribution.csv",
        index=False
    )


    # ======================================
    # 5. Generate bar chart
    # ======================================

    plt.figure(figsize=(9, 6))

    bars = plt.bar(
        frequencies.index.astype(str),
        frequencies.values,
        edgecolor="black",
        alpha=0.8
    )

    plt.title(f"Category Distribution: {column}")
    plt.xlabel("Category")
    plt.ylabel("Frequency")

    # Display frequency and percentage above each bar
    for bar, count, percentage in zip(
        bars,
        frequencies.values,
        percentages.values
    ):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count}\n({percentage:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9
        )

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        COLUMN_DIR / "bar_chart.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ======================================
    # 6. Calculate statistics
    # ======================================

    mode_value = series.mode().iloc[0]

    statistics = {
        "Column": column,
        "Variable Type": (
            "Ordinal - Target"
            if column == TARGET_COLUMN
            else (
                "Ordinal"
                if column in ORDINAL_COLUMNS
                else "Nominal"
            )
        ),
        "Total Observations": len(series),
        "Unique Categories": series.nunique(),
        "Most Frequent Category": mode_value,
        "Highest Frequency": frequencies.max(),
        "Lowest Frequency": frequencies.min()
    }

    all_statistics.append(statistics)


    # ======================================
    # 7. Save individual summary
    # ======================================

    with open(
        COLUMN_DIR / "statistical_summary.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(f"CATEGORICAL ANALYSIS: {column}\n")
        file.write("=" * 50 + "\n\n")

        file.write(f"Dataset: {INPUT_FILE.name}\n")
        file.write(f"Analysis date: {datetime.now()}\n\n")

        file.write("GENERAL STATISTICS\n")
        file.write("-" * 50 + "\n")

        for key, value in statistics.items():
            file.write(f"{key}: {value}\n")

        file.write("\nFREQUENCY DISTRIBUTION\n")
        file.write("-" * 50 + "\n")

        file.write(frequency_report.to_string(index=False))


# ==========================================
# 8. Save overall summary
# ==========================================

if all_statistics:

    summary_df = pd.DataFrame(all_statistics)

    summary_df.to_csv(
        REPORT_DIR / "overall_categorical_summary.csv",
        index=False
    )


# ==========================================
# 9. Save general report
# ==========================================

with open(
    REPORT_DIR / "analysis_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("CATEGORICAL DISTRIBUTION ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(f"Total rows: {len(df)}\n")
    file.write(f"Analyzed columns: {len(all_statistics)}\n")
    file.write(f"Analysis date: {datetime.now()}\n\n")

    file.write("ANALYSIS METHODS\n")
    file.write("-" * 60 + "\n")

    file.write("1. Bar charts for category frequency distributions.\n")
    file.write("2. Frequency counts for each category.\n")
    file.write("3. Percentage distribution for each category.\n")
    file.write("4. Most frequent category identification.\n\n")

    file.write("ANALYZED COLUMNS\n")
    file.write("-" * 60 + "\n")

    for column in columns_to_analyze:
        file.write(f"- {column}\n")


# ==========================================
# 10. Display results
# ==========================================

print("\nCATEGORICAL DISTRIBUTION ANALYSIS")
print("=" * 60)

if all_statistics:
    print(pd.DataFrame(all_statistics).to_string(index=False))
else:
    print("No columns were successfully analyzed.")

print("\nAnalysis completed successfully.")
print(f"Reports saved in:\n{REPORT_DIR.resolve()}")
