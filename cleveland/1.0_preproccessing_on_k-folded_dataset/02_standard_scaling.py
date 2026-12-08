
from pathlib import Path

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "01_categorical_encoding"
OUTPUT_DIR = BASE_DIR / "02_standard_scaling"

N_SPLITS = 5

TARGET_COLUMN = "num"

FEATURE_NAMES = [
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
]

COLUMN_NAMES = FEATURE_NAMES + [TARGET_COLUMN]


# --------------------------------------------------
# Create output directory
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Validate input directory
# --------------------------------------------------

if not INPUT_DIR.exists():
    raise FileNotFoundError(
        f"Input directory not found: {INPUT_DIR}"
    )


# --------------------------------------------------
# Process each fold independently
# --------------------------------------------------

for fold in range(1, N_SPLITS + 1):

    print(f"\nProcessing fold {fold}...")

    # Input paths
    train_path = INPUT_DIR / f"train_fold_{fold}.csv"
    test_path = INPUT_DIR / f"test_fold_{fold}.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {test_path}"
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

    # Separate features and target
    X_train = train_df[FEATURE_NAMES]
    y_train = train_df[TARGET_COLUMN]

    X_test = test_df[FEATURE_NAMES]
    y_test = test_df[TARGET_COLUMN]

    # Validate target values
    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError(
            f"Invalid target values in training fold {fold}."
        )

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError(
            f"Invalid target values in testing fold {fold}."
        )

    # --------------------------------------------------
    # Fit scaler ONLY on training data
    # --------------------------------------------------

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    # Transform test data using the same fitted scaler
    X_test_scaled = scaler.transform(X_test)

    # Convert scaled arrays back to DataFrames
    X_train_scaled_df = pd.DataFrame(
        X_train_scaled,
        columns=FEATURE_NAMES
    )

    X_test_scaled_df = pd.DataFrame(
        X_test_scaled,
        columns=FEATURE_NAMES
    )

    # Restore target column without scaling
    train_scaled_df = X_train_scaled_df.copy()
    train_scaled_df[TARGET_COLUMN] = y_train.reset_index(drop=True)

    test_scaled_df = X_test_scaled_df.copy()
    test_scaled_df[TARGET_COLUMN] = y_test.reset_index(drop=True)

    # Ensure consistent column order
    train_scaled_df = train_scaled_df[COLUMN_NAMES]
    test_scaled_df = test_scaled_df[COLUMN_NAMES]

    # --------------------------------------------------
    # Create fold-specific output directory
    # --------------------------------------------------

    fold_output_dir = OUTPUT_DIR / f"fold_{fold}"
    fold_output_dir.mkdir(parents=True, exist_ok=True)

    # Save scaled training dataset
    train_scaled_df.to_csv(
        fold_output_dir / f"train_fold_{fold}_scaled.csv",
        index=False,
        header=False
    )

    # Save scaled testing dataset
    test_scaled_df.to_csv(
        fold_output_dir / f"test_fold_{fold}_scaled.csv",
        index=False,
        header=False
    )

    # Save fitted scaler
    joblib.dump(
        scaler,
        fold_output_dir / f"standard_scaler_fold_{fold}.pkl"
    )

    print(f"  Training samples: {len(train_scaled_df)}")
    print(f"  Testing samples: {len(test_scaled_df)}")
    print(f"  Scaled features: {len(FEATURE_NAMES)}")
    print(f"  Scaler saved: standard_scaler_fold_{fold}.pkl")


# --------------------------------------------------
# Save feature names
# --------------------------------------------------

with open(
    OUTPUT_DIR / "feature_names.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("STANDARD SCALED DATASET FEATURE NAMES\n")
    file.write("=" * 45 + "\n\n")

    for index, name in enumerate(COLUMN_NAMES, start=1):
        file.write(f"{index}. {name}\n")


# --------------------------------------------------
# Save processing summary
# --------------------------------------------------

with open(
    OUTPUT_DIR / "scaling_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("STANDARD SCALING SUMMARY\n")
    file.write("=" * 45 + "\n\n")

    file.write("Scaling method: StandardScaler\n")
    file.write("Number of folds: 5\n")
    file.write("Number of scaled features: 20\n")
    file.write("Target column: num (not scaled)\n\n")

    file.write("Scaling procedure:\n")
    file.write("- Each fold has its own independent scaler.\n")
    file.write("- Scaler is fitted only on training data.\n")
    file.write("- Test data is transformed using the training scaler.\n")
    file.write("- All input features are scaled, including ordinal features.\n")
    file.write("- Target labels remain unchanged.\n")

print("\n" + "=" * 45)
print("STANDARD SCALING COMPLETED")
print(f"Results saved in: {OUTPUT_DIR}")
print("=" * 45)
