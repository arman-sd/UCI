
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "processed.cleveland_cleaned.csv"

OUTPUT_DIR = BASE_DIR / "stratified_5_fold.py_reports"

N_SPLITS = 5
RANDOM_STATE = 42

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

TARGET_COLUMN = "num"


# --------------------------------------------------
# Create output directory
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load dataset
# --------------------------------------------------

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(
    DATASET_PATH,
    header=None,
    names=COLUMN_NAMES
)

print(f"Dataset loaded: {len(df)} rows")


# --------------------------------------------------
# Convert target column to binary
# --------------------------------------------------

df[TARGET_COLUMN] = pd.to_numeric(
    df[TARGET_COLUMN],
    errors="raise"
)

df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0).astype(int)

print("\nTarget distribution after binary conversion:")
print(df[TARGET_COLUMN].value_counts().sort_index())


# --------------------------------------------------
# Check class distribution
# --------------------------------------------------

class_counts = df[TARGET_COLUMN].value_counts()

if len(class_counts) != 2:
    raise ValueError(
        "The target column must contain exactly two classes (0 and 1)."
    )

if class_counts.min() < N_SPLITS:
    raise ValueError(
        "Each class must have at least 5 samples for stratified 5-fold splitting."
    )


# --------------------------------------------------
# Create stratified 5-fold splits
# --------------------------------------------------

X = df.drop(columns=[TARGET_COLUMN])
y = df[TARGET_COLUMN]

skf = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# --------------------------------------------------
# Generate and save train/test datasets
# --------------------------------------------------

fold_summary = []

for fold_number, (train_indices, test_indices) in enumerate(
    skf.split(X, y),
    start=1
):

    train_df = df.iloc[train_indices]
    test_df = df.iloc[test_indices]

    # Save training dataset
    train_path = OUTPUT_DIR / f"train_fold_{fold_number}.csv"

    train_df.to_csv(
        train_path,
        index=False,
        header=False
    )

    # Save testing dataset
    test_path = OUTPUT_DIR / f"test_fold_{fold_number}.csv"

    test_df.to_csv(
        test_path,
        index=False,
        header=False
    )

    # Record fold information
    fold_summary.append({
        "Fold": fold_number,
        "Train Samples": len(train_df),
        "Test Samples": len(test_df),
        "Train Class 0": (train_df[TARGET_COLUMN] == 0).sum(),
        "Train Class 1": (train_df[TARGET_COLUMN] == 1).sum(),
        "Test Class 0": (test_df[TARGET_COLUMN] == 0).sum(),
        "Test Class 1": (test_df[TARGET_COLUMN] == 1).sum()
    })

    print(f"\nFold {fold_number} completed:")
    print(f"  Training samples: {len(train_df)}")
    print(f"  Testing samples:  {len(test_df)}")
    print(f"  Training files:   {train_path.name}")
    print(f"  Testing files:    {test_path.name}")


# --------------------------------------------------
# Save fold summary
# --------------------------------------------------

summary_df = pd.DataFrame(fold_summary)

summary_df.to_csv(
    OUTPUT_DIR / "fold_summary.csv",
    index=False
)


# --------------------------------------------------
# Final report
# --------------------------------------------------

with open(
    OUTPUT_DIR / "analysis_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("STRATIFIED 5-FOLD CROSS-VALIDATION\n")
    file.write("=" * 45 + "\n\n")

    file.write(f"Original dataset: {DATASET_PATH.name}\n")
    file.write(f"Total samples: {len(df)}\n")
    file.write(f"Number of folds: {N_SPLITS}\n")
    file.write(f"Random state: {RANDOM_STATE}\n\n")

    file.write("Binary target distribution:\n")
    file.write(
        df[TARGET_COLUMN].value_counts()
        .sort_index()
        .to_string()
    )

    file.write("\n\nFold summary:\n")
    file.write(summary_df.to_string(index=False))

print("\n" + "=" * 45)
print("STRATIFIED 5-FOLD SPLITTING COMPLETED")
print(f"Results saved in: {OUTPUT_DIR}")
print("=" * 45)
