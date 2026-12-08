
from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "01_categorical_encoding"

N_SPLITS = 5

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

ONE_HOT_COLUMNS = ["cp", "restecg", "thal"]
ORDINAL_COLUMNS = ["slope", "ca"]

# Explicit category definitions ensure that every fold
# produces exactly the same one-hot encoded columns.
ONE_HOT_CATEGORIES = [
    [1, 2, 3, 4],  # cp
    [0, 1, 2],        # fbs
    [3, 6, 7]      # thal
]

ORDINAL_CATEGORIES = [
    [1, 2, 3],     # slope
    [0, 1, 2, 3]   # ca
]


# --------------------------------------------------
# Create output directory
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Initialize encoders
# --------------------------------------------------

# Compatibility with older and newer scikit-learn versions
try:
    one_hot_encoder = OneHotEncoder(
        categories=ONE_HOT_CATEGORIES,
        handle_unknown="error",
        sparse_output=False,
        dtype=int
    )
except TypeError:
    one_hot_encoder = OneHotEncoder(
        categories=ONE_HOT_CATEGORIES,
        handle_unknown="error",
        sparse=False,
        dtype=int
    )

ordinal_encoder = OrdinalEncoder(
    categories=ORDINAL_CATEGORIES,
    dtype=int
)


# --------------------------------------------------
# Encoding function
# --------------------------------------------------

def encode_dataset(df, one_hot_encoded, ordinal_encoded):
    """
    Replace categorical columns with their encoded values
    while preserving the original column order.
    """

    one_hot_df = pd.DataFrame(
        one_hot_encoded,
        columns=one_hot_encoder.get_feature_names_out(
            ONE_HOT_COLUMNS
        ),
        index=df.index
    )

    ordinal_df = pd.DataFrame(
        ordinal_encoded,
        columns=ORDINAL_COLUMNS,
        index=df.index
    )

    result_columns = []

    for column in df.columns:

        if column in ONE_HOT_COLUMNS:

            # Insert the corresponding one-hot columns
            encoded_columns = [
                name for name in one_hot_df.columns
                if name.startswith(f"{column}_")
            ]

            result_columns.append(
                one_hot_df[encoded_columns]
            )

        elif column in ORDINAL_COLUMNS:

            # Replace the original column with its ordinal values
            result_columns.append(
                ordinal_df[[column]]
            )

        else:

            # Keep all other columns unchanged
            result_columns.append(
                df[[column]]
            )

    return pd.concat(result_columns, axis=1)


# --------------------------------------------------
# Validate categorical values
# --------------------------------------------------

def validate_categories(df, filename):

    allowed_categories = {
        "cp": set(ONE_HOT_CATEGORIES[0]),
        "restecg": set(ONE_HOT_CATEGORIES[1]),
        "thal": set(ONE_HOT_CATEGORIES[2]),
        "slope": set(ORDINAL_CATEGORIES[0]),
        "ca": set(ORDINAL_CATEGORIES[1])
    }

    for column, allowed in allowed_categories.items():

        actual = set(df[column].dropna().unique())
        unexpected = actual - allowed

        if unexpected:
            raise ValueError(
                f"Unexpected values in '{column}' "
                f"of {filename}: {unexpected}"
            )

        if df[column].isna().any():
            raise ValueError(
                f"Missing values found in '{column}' "
                f"of {filename}."
            )


# --------------------------------------------------
# Process all five folds
# --------------------------------------------------

for fold in range(1, N_SPLITS + 1):

    train_filename = f"train_fold_{fold}.csv"
    test_filename = f"test_fold_{fold}.csv"

    train_path = BASE_DIR / train_filename
    test_path = BASE_DIR / test_filename

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing train/test files for fold {fold}."
        )

    print(f"\nProcessing fold {fold}...")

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

    # Validate categorical values
    validate_categories(train_df, train_filename)
    validate_categories(test_df, test_filename)

    # Fit encoders ONLY on training data
    one_hot_encoder.fit(train_df[ONE_HOT_COLUMNS])
    ordinal_encoder.fit(train_df[ORDINAL_COLUMNS])

    # Transform training data
    train_one_hot = one_hot_encoder.transform(
        train_df[ONE_HOT_COLUMNS]
    )

    train_ordinal = ordinal_encoder.transform(
        train_df[ORDINAL_COLUMNS]
    )

    encoded_train = encode_dataset(
        train_df,
        train_one_hot,
        train_ordinal
    )

    # Transform testing data using the same fitted encoders
    test_one_hot = one_hot_encoder.transform(
        test_df[ONE_HOT_COLUMNS]
    )

    test_ordinal = ordinal_encoder.transform(
        test_df[ORDINAL_COLUMNS]
    )

    encoded_test = encode_dataset(
        test_df,
        test_one_hot,
        test_ordinal
    )

    # Save encoded datasets without headers
    encoded_train.to_csv(
        OUTPUT_DIR / train_filename,
        index=False,
        header=False
    )

    encoded_test.to_csv(
        OUTPUT_DIR / test_filename,
        index=False,
        header=False
    )

    print(f"  Training samples: {len(encoded_train)}")
    print(f"  Testing samples: {len(encoded_test)}")
    print(f"  Encoded features: {len(encoded_train.columns)}")


# --------------------------------------------------
# Save feature names and encoding documentation
# --------------------------------------------------

feature_names = list(encoded_train.columns)

with open(
    OUTPUT_DIR / "feature_names.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("ENCODED DATASET FEATURE NAMES\n")
    file.write("=" * 40 + "\n\n")

    for index, name in enumerate(feature_names, start=1):
        file.write(f"{index}. {name}\n")


with open(
    OUTPUT_DIR / "encoding_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("CATEGORICAL ENCODING SUMMARY\n")
    file.write("=" * 40 + "\n\n")

    file.write("One-hot encoding:\n")
    file.write("  cp: 1, 2, 3, 4\n")
    file.write("  fbs: 0, 1\n")
    file.write("  thal: 3, 6, 7\n\n")

    file.write("Ordinal encoding:\n")
    file.write("  slope: 1 < 2 < 3\n")
    file.write("  ca: 0 < 1 < 2 < 3\n\n")

    file.write("All encoders were fitted separately on each\n")
    file.write("training fold and applied to its corresponding test fold.\n\n")

    file.write(f"Original feature count: {len(COLUMN_NAMES)}\n")
    file.write(f"Encoded feature count: {len(feature_names)}\n")
    file.write(f"Number of folds: {N_SPLITS}\n")


print("\n" + "=" * 45)
print("CATEGORICAL ENCODING COMPLETED")
print(f"Results saved in: {OUTPUT_DIR}")
print("=" * 45)
