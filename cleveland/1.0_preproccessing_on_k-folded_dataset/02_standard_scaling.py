from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "01_categorical_encoding"
OUTPUT_DIR = BASE_DIR / "02_standard_scaling"

N_SPLITS = 5

# Column names after categorical encoding
COLUMN_NAMES = [
    "age",
    "sex",
    "cp_1.0",
    "cp_2.0",
    "cp_3.0",
    "cp_4.0",
    "trestbps",
    "chol",
    "fbs",
    "restecg_0.0",
    "restecg_1.0",
    "restecg_2.0",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal_3.0",
    "thal_6.0",
    "thal_7.0",
    "num"
]

# Features to be scaled
SCALED_COLUMNS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "slope",
    "ca"
]

TARGET_COLUMN = "num"


# --------------------------------------------------
# Create output directory
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Validate configuration
# --------------------------------------------------

if not INPUT_DIR.exists():
    raise FileNotFoundError(
        f"Input directory not found: {INPUT_DIR}"
    )

for column in SCALED_COLUMNS:
    if column not in COLUMN_NAMES:
        raise ValueError(
            f"Scaling column '{column}' is not in COLUMN_NAMES."
        )

if TARGET_COLUMN in SCALED_COLUMNS:
    raise ValueError("The target column must not be scaled.")


# --------------------------------------------------
# Process each fold independently
# --------------------------------------------------

summary = []

for fold in range(1, N_SPLITS + 1):

    print(f"\nProcessing fold {fold}...")

    # Input file paths
    train_path = INPUT_DIR / f"train_fold_{fold}.csv"
    test_path = INPUT_DIR / f"test_fold_{fold}.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing train/test files for fold {fold}."
        )

    # Load datasets
    train_df = pd.read_csv(
        train_path,
        header=None,
        names=COLUMN_NAMES
    )

    test_df = pd.read_csv(
        test_path,
        header=None,
        names=COLUMN_NAMES
    )

    # Check dataset dimensions
    if list(train_df.columns) != list(test_df.columns):
        raise ValueError(
            f"Train/test columns do not match in fold {fold}."
        )

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"Empty train or test dataset in fold {fold}."
        )

    # Convert selected features to numeric
    for column in SCALED_COLUMNS:
        train_df[column] = pd.to_numeric(
            train_df[column],
            errors="raise"
        )

        test_df[column] = pd.to_numeric(
            test_df[column],
            errors="raise"
        )

    # Check for missing values
    if train_df[SCALED_COLUMNS].isna().any().any():
        raise ValueError(
            f"Missing values in training features of fold {fold}."
        )

    if test_df[SCALED_COLUMNS].isna().any().any():
        raise ValueError(
            f"Missing values in testing features of fold {fold}."
        )

    # --------------------------------------------------
    # Fit scaler ONLY on training data
    # --------------------------------------------------

    scaler = StandardScaler()

    scaler.fit(train_df[SCALED_COLUMNS])

    # Transform training data
    train_df[SCALED_COLUMNS] = scaler.transform(
        train_df[SCALED_COLUMNS]
    )

    # Transform testing data using the training scaler
    test_df[SCALED_COLUMNS] = scaler.transform(
        test_df[SCALED_COLUMNS]
    )

    # --------------------------------------------------
    # Create fold-specific output directory
    # --------------------------------------------------

    fold_output_dir = OUTPUT_DIR / f"fold_{fold}"

    fold_output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save scaled training dataset
    train_df.to_csv(
        fold_output_dir / f"train_fold_{fold}.csv",
        index=False,
        header=False
    )

    # Save scaled testing dataset
    test_df.to_csv(
        fold_output_dir / f"test_fold_{fold}.csv",
        index=False,
        header=False
    )

    # Save fitted scaler
    joblib.dump(
        scaler,
        fold_output_dir / f"standard_scaler_fold_{fold}.joblib"
    )

    # --------------------------------------------------
    # Record scaling information
    # --------------------------------------------------

    fold_summary = {
        "Fold": fold,
        "Training Samples": len(train_df),
        "Testing Samples": len(test_df),
        "Number of Scaled Features": len(SCALED_COLUMNS)
    }

    summary.append(fold_summary)

    print(f"  Training samples: {len(train_df)}")
    print(f"  Testing samples: {len(test_df)}")
    print(f"  Scaled features: {len(SCALED_COLUMNS)}")
    print(f"  Saved to: {fold_output_dir}")


# --------------------------------------------------
# Save feature names
# --------------------------------------------------

with open(
    OUTPUT_DIR / "feature_names.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("DATASET FEATURE NAMES\n")
    file.write("=" * 40 + "\n\n")

    for index, name in enumerate(COLUMN_NAMES, start=1):
        file.write(f"{index}. {name}\n")


# --------------------------------------------------
# Save scaling summary
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT_DIR / "scaling_summary.csv",
    index=False
)

with open(
    OUTPUT_DIR / "scaling_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("STANDARD SCALING SUMMARY\n")
    file.write("=" * 45 + "\n\n")

    file.write("Scaling method: StandardScaler\n")
    file.write(f"Number of folds: {N_SPLITS}\n")
    file.write(f"Number of scaled features: {len(SCALED_COLUMNS)}\n")
    file.write(f"Target column: {TARGET_COLUMN} (not scaled)\n\n")

    file.write("Scaled columns:\n")

    for column in SCALED_COLUMNS:
        file.write(f"  - {column}\n")

    file.write("\nScaling procedure:\n")
    file.write("- Each fold has its own independent scaler.\n")
    file.write("- Scaler is fitted only on training data.\n")
    file.write("- Test data is transformed using the training scaler.\n")
    file.write("- One-hot encoded features remain unchanged.\n")
    file.write("- Target labels remain unchanged.\n\n")

    file.write("Fold summary:\n")
    file.write(summary_df.to_string(index=False))


# --------------------------------------------------
# Completion
# --------------------------------------------------

print("\n" + "=" * 50)
print("STANDARD SCALING COMPLETED")
print(f"Results saved in: {OUTPUT_DIR}")
print("=" * 50)
