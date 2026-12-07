
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from datetime import datetime


# ==========================================
# 1. Configuration
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "processed.cleveland_cleaned.csv"

REPORT_DIR = BASE_DIR / "correlation_analysis.py_reports"

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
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

print(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")


# ==========================================
# 3. Calculate correlation matrix
# ==========================================

correlation_matrix = df.corr(method="pearson")


# ==========================================
# 4. Create report directory
# ==========================================

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 5. Generate correlation heatmap
# ==========================================

plt.figure(figsize=(14, 11))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    square=True,
    linewidths=0.5,
    cbar_kws={
        "label": "Pearson Correlation Coefficient"
    }
)

plt.title(
    "Correlation Heatmap - Cleveland Heart Disease Dataset",
    fontsize=15,
    pad=20
)

plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 6. Save correlation matrix
# ==========================================

correlation_matrix.to_csv(
    REPORT_DIR / "correlation_matrix.csv"
)


# ==========================================
# 7. Save analysis summary
# ==========================================

with open(
    REPORT_DIR / "correlation_analysis_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("CORRELATION ANALYSIS REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Dataset: {INPUT_FILE.name}\n")
    file.write(f"Analysis date: {datetime.now()}\n")
    file.write(f"Number of rows: {len(df)}\n")
    file.write(f"Number of columns: {len(df.columns)}\n\n")

    file.write("ANALYSIS METHOD\n")
    file.write("-" * 60 + "\n")

    file.write(
        "Pearson correlation coefficient was used to calculate "
        "pairwise correlations between all columns.\n\n"
    )

    file.write("CORRELATION INTERPRETATION\n")
    file.write("-" * 60 + "\n")

    file.write(" +1: Perfect positive linear correlation.\n")
    file.write("  0: No linear correlation.\n")
    file.write(" -1: Perfect negative linear correlation.\n\n")

    file.write("CORRELATION MATRIX\n")
    file.write("-" * 60 + "\n")

    file.write(correlation_matrix.to_string())


# ==========================================
# 8. Display results
# ==========================================

print("\nCORRELATION MATRIX")
print("=" * 60)

print(correlation_matrix.round(3))

print("\nAnalysis completed successfully.")

print(f"\nHeatmap saved to:")
print(REPORT_DIR / "correlation_heatmap.png")

print(f"\nCorrelation matrix saved to:")
print(REPORT_DIR / "correlation_matrix.csv")
