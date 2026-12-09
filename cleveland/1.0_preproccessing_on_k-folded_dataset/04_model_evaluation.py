
"""
04_model_evaluation.py

Evaluate the five saved GA-optimized MLP models on their corresponding
untouched test folds.

Expected directory structure:

project/
│
├── 02_standard_scaling/
│   ├── fold_1/
│   │   └── test_fold_1.csv
│   ├── fold_2/
│   │   └── test_fold_2.csv
│   └── ...
│
├── 03_genetic_algorithm/
│   ├── fold_1/
│   │   └── GA_P20_G50_CR0.8_MR0.2_EL2_E100_ES10_MD0.0001/
│   │       └── best_model.pth
│   └── ...
│
└── 04_model_evaluation.py

The script does not train models or optimize thresholds.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    fbeta_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

SCALING_DIR = BASE_DIR / "02_standard_scaling"
GA_DIR = BASE_DIR / "03_genetic_algorithm"
OUTPUT_DIR = BASE_DIR / "04_model_evaluation"

# Must match the experiment directory produced by your GA.
EXPERIMENT_NAME = (
    "GA_P20_G50_CR0.8_MR0.2_EL2_E100_ES10_MD0.0001"
)

N_FOLDS = 5

# Your encoded dataset contains 20 input features and one target.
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
    "num",
]

TARGET_COLUMN = "num"

FEATURE_COLUMNS = [
    column for column in COLUMN_NAMES
    if column != TARGET_COLUMN
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Set to True to save individual prediction CSV files.
SAVE_PREDICTIONS = True

# Set to True to save confusion matrix plots.
SAVE_CONFUSION_MATRICES = True


# ============================================================
# 2. MODEL DEFINITION
# ============================================================

def get_activation(activation_name):
    """Return the activation module used by the GA."""

    activation_name = activation_name.lower()

    activations = {
        "relu": nn.ReLU,
        "leakyrelu": nn.LeakyReLU,
        "leaky_relu": nn.LeakyReLU,
        "elu": nn.ELU,
        "tanh": nn.Tanh,
    }

    if activation_name not in activations:
        raise ValueError(
            f"Unsupported activation: {activation_name}"
        )

    return activations[activation_name]


def build_network(hidden_layers, activation_name, dropout):
    """
    Build the MLP as a Sequential model.

    The network consists of:
        Linear -> Activation -> Dropout (if dropout > 0)
        ...
        Linear -> Output
    """

    activation_class = get_activation(activation_name)

    layers = []
    input_size = len(FEATURE_COLUMNS)

    for hidden_size in hidden_layers:
        layers.append(
            nn.Linear(input_size, int(hidden_size))
        )

        layers.append(activation_class())

        if float(dropout) > 0:
            layers.append(
                nn.Dropout(float(dropout))
            )

        input_size = int(hidden_size)

    layers.append(nn.Linear(input_size, 1))

    return nn.Sequential(*layers)


# ============================================================
# 3. CHECKPOINT UTILITIES
# ============================================================

def get_first_existing(dictionary, possible_keys):
    """Return the first available key from a dictionary."""

    for key in possible_keys:
        if key in dictionary:
            return dictionary[key]

    raise KeyError(
        f"None of these keys were found: {possible_keys}\n"
        f"Available keys: {list(dictionary.keys())}"
    )


def extract_checkpoint_information(checkpoint):
    """
    Extract architecture, threshold, and state dictionary.

    This supports common checkpoint key names. If your GA script
    uses different names, adjust the candidate lists below.
    """

    architecture = get_first_existing(
        checkpoint,
        ["architecture", "model_config", "hyperparameters"]
    )

    hidden_layers = get_first_existing(
        architecture,
        ["hidden_layers", "hidden_sizes"]
    )

    activation = get_first_existing(
        architecture,
        ["activation", "activation_function"]
    )

    dropout = get_first_existing(
        architecture,
        ["dropout", "dropout_rate"]
    )

    threshold = get_first_existing(
        checkpoint,
        ["threshold", "best_threshold", "decision_threshold"]
    )

    state_dict = get_first_existing(
        checkpoint,
        ["model_state_dict", "state_dict", "model_weights"]
    )

    return {
        "hidden_layers": [int(x) for x in hidden_layers],
        "activation": str(activation),
        "dropout": float(dropout),
        "threshold": float(threshold),
        "state_dict": state_dict,
    }


def normalize_state_dict_keys(state_dict):
    """
    Remove common model prefixes if the saved model used a wrapper
    such as self.network, self.layers, or self.model.
    """

    prefixes = [
        "network.",
        "layers.",
        "model.",
        "net.",
    ]

    normalized = dict(state_dict)

    for prefix in prefixes:
        if normalized and all(
            key.startswith(prefix) for key in normalized
        ):
            normalized = {
                key[len(prefix):]: value
                for key, value in normalized.items()
            }
            break

    return normalized


def load_model(checkpoint_path):
    """Load a saved MLP model and its validation-selected threshold."""

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found:\n{checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False,
    )

    info = extract_checkpoint_information(checkpoint)

    model = build_network(
        hidden_layers=info["hidden_layers"],
        activation_name=info["activation"],
        dropout=info["dropout"],
    )

    state_dict = normalize_state_dict_keys(
        info["state_dict"]
    )

    try:
        model.load_state_dict(state_dict)
    except RuntimeError as error:
        raise RuntimeError(
            f"Could not load model weights from:\n"
            f"{checkpoint_path}\n\n"
            f"This usually means the evaluation model structure "
            f"does not exactly match the GA model structure.\n\n"
            f"Original error:\n{error}"
        ) from error

    model.to(DEVICE)
    model.eval()

    return model, info


# ============================================================
# 4. DATA LOADING
# ============================================================

def load_test_data(fold_number):
    """
    Load one scaled test fold.

    The scaling script saved CSV files without headers.
    The function also handles files that contain a header row.
    """

    csv_path = (
        SCALING_DIR
        / f"fold_{fold_number}"
        / f"test_fold_{fold_number}.csv"
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Test CSV not found:\n{csv_path}"
        )

    df = pd.read_csv(csv_path, header=None)

    # If the first row contains column names, remove it.
    first_row = pd.to_numeric(
        df.iloc[0],
        errors="coerce"
    )

    if first_row.isna().any():
        df = df.iloc[1:].reset_index(drop=True)

    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Fold {fold_number}: expected "
            f"{len(COLUMN_NAMES)} columns, "
            f"but found {df.shape[1]}."
        )

    df.columns = COLUMN_NAMES

    # Convert all columns to numeric values.
    df = df.apply(pd.to_numeric, errors="coerce")

    if df.isna().any().any():
        raise ValueError(
            f"Fold {fold_number}: missing or non-numeric values "
            f"were found in the test dataset."
        )

    X = df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    unique_targets = set(np.unique(y))

    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            f"Fold {fold_number}: target must contain only 0 and 1. "
            f"Found: {unique_targets}"
        )

    return X, y, df


# ============================================================
# 5. METRIC CALCULATION
# ============================================================

def calculate_metrics(y_true, y_pred, y_prob):
    """Calculate classification metrics from predictions."""

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    metrics = {
        "F2": fbeta_score(
            y_true, y_pred, beta=2, zero_division=0
        ),
        "F1": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "Specificity": specificity,
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),
        "ROC_AUC": np.nan,
        "PR_AUC": np.nan,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    # ROC-AUC requires both classes to be present.
    if len(np.unique(y_true)) == 2:
        metrics["ROC_AUC"] = roc_auc_score(
            y_true, y_prob
        )

    # Average precision is used as the PR-AUC summary.
    if np.sum(y_true) > 0:
        metrics["PR_AUC"] = average_precision_score(
            y_true, y_prob
        )

    return metrics


# ============================================================
# 6. PREDICTION
# ============================================================

def predict(model, X, threshold):
    """Generate probabilities and binary predictions."""

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE,
    )

    model.eval()

    with torch.no_grad():
        logits = model(X_tensor).squeeze(1)
        probabilities = torch.sigmoid(logits)

    probabilities = probabilities.cpu().numpy()

    predictions = (
        probabilities >= threshold
    ).astype(np.int64)

    return probabilities, predictions


# ============================================================
# 7. OUTPUT UTILITIES
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    fold_number,
    output_directory,
):
    """Save a confusion matrix plot for one fold."""

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(cm)

    ax.set_title(
        f"Confusion Matrix - Fold {fold_number}"
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["No Disease (0)", "Disease (1)"])
    ax.set_yticklabels(["No Disease (0)", "Disease (1)"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=13,
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    output_path = (
        output_directory
        / f"fold_{fold_number}_confusion_matrix.png"
    )

    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_metrics_comparison(metrics_df, output_directory):
    """Create a comparison chart for the five folds."""

    metric_names = [
        "F2",
        "F1",
        "Precision",
        "Recall",
        "Specificity",
        "Accuracy",
        "ROC_AUC",
        "PR_AUC",
    ]

    available_metrics = [
        metric for metric in metric_names
        if metric in metrics_df.columns
    ]

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(metrics_df))
    width = 0.1

    for index, metric in enumerate(available_metrics):
        offset = (
            index - (len(available_metrics) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            metrics_df[metric],
            width,
            label=metric,
        )

    ax.set_title("Test Performance Across Five Folds")
    ax.set_xlabel("Fold")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"Fold {i}" for i in metrics_df["Fold"]]
    )
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        output_directory / "metrics_comparison.png",
        dpi=300,
    )

    plt.close(fig)


# ============================================================
# 8. MAIN EVALUATION
# ============================================================

def main():

    print("=" * 65)
    print("MLP GENETIC ALGORITHM - TEST SET EVALUATION")
    print("=" * 65)

    print(f"Device: {DEVICE}")
    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Number of folds: {N_FOLDS}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_fold_metrics = []
    all_predictions = []

    # --------------------------------------------------------
    # Evaluate each fold
    # --------------------------------------------------------

    for fold_number in range(1, N_FOLDS + 1):

        print("\n" + "-" * 65)
        print(f"EVALUATING FOLD {fold_number}")
        print("-" * 65)

        fold_output_dir = (
            OUTPUT_DIR / f"fold_{fold_number}"
        )

        fold_output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        checkpoint_path = (
            GA_DIR
            / f"fold_{fold_number}"
            / EXPERIMENT_NAME
            / "best_model.pth"
        )

        # Load the fold-specific model.
        model, model_info = load_model(
            checkpoint_path
        )

        threshold = model_info["threshold"]

        print("Model architecture:")
        print(f"  Hidden layers: {model_info['hidden_layers']}")
        print(f"  Activation:    {model_info['activation']}")
        print(f"  Dropout:       {model_info['dropout']}")
        print(f"  Threshold:     {threshold:.4f}")

        # Load the corresponding untouched test fold.
        X_test, y_test, test_df = load_test_data(
            fold_number
        )

        print(f"\nTest samples: {len(y_test)}")
        print(
            "Actual class distribution:",
            dict(zip(
                *np.unique(y_test, return_counts=True)
            )),
        )

        # Predict using the saved threshold.
        y_prob, y_pred = predict(
            model,
            X_test,
            threshold,
        )

        # Calculate metrics.
        metrics = calculate_metrics(
            y_test,
            y_pred,
            y_prob,
        )

        metrics["Fold"] = fold_number
        metrics["Threshold"] = threshold
        metrics["Test_Samples"] = len(y_test)

        all_fold_metrics.append(metrics)

        # Save predictions.
        predictions_df = pd.DataFrame({
            "Actual": y_test,
            "Probability": y_prob,
            "Predicted": y_pred,
            "Threshold": threshold,
        })

        predictions_df.insert(
            0,
            "Fold",
            fold_number,
        )

        all_predictions.append(predictions_df)

        if SAVE_PREDICTIONS:
            predictions_df.to_csv(
                fold_output_dir / "predictions.csv",
                index=False,
            )

        # Save confusion matrix.
        if SAVE_CONFUSION_MATRICES:
            save_confusion_matrix(
                y_test,
                y_pred,
                fold_number,
                fold_output_dir,
            )

        # Save fold metrics.
        pd.DataFrame([metrics]).to_csv(
            fold_output_dir / "metrics.csv",
            index=False,
        )

        print("\nTest metrics:")

        for metric_name, value in metrics.items():
            if isinstance(value, (float, np.floating)):
                print(f"  {metric_name:<15}: {value:.4f}")
            else:
                print(f"  {metric_name:<15}: {value}")

    # ========================================================
    # 9. AGGREGATE RESULTS
    # ========================================================

    print("\n" + "=" * 65)
    print("AGGREGATED TEST RESULTS")
    print("=" * 65)

    metrics_df = pd.DataFrame(all_fold_metrics)

    metric_columns = [
        "F2",
        "F1",
        "Precision",
        "Recall",
        "Specificity",
        "Accuracy",
        "ROC_AUC",
        "PR_AUC",
    ]

    # Mean and standard deviation across the five folds.
    summary_df = pd.DataFrame({
        "Metric": metric_columns,
        "Mean": [
            metrics_df[column].mean()
            for column in metric_columns
        ],
        "Std": [
            metrics_df[column].std(ddof=1)
            for column in metric_columns
        ],
    })

    metrics_df.to_csv(
        OUTPUT_DIR / "fold_metrics.csv",
        index=False,
    )

    summary_df.to_csv(
        OUTPUT_DIR / "mean_std_metrics.csv",
        index=False,
    )

    print("\nMean and standard deviation:")
    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    # ========================================================
    # 10. POOLED OUT-OF-FOLD RESULTS
    # ========================================================

    # Each sample is evaluated by the model trained without
    # that sample. Combine the five test-fold predictions.
    combined_predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    pooled_metrics = calculate_metrics(
        combined_predictions["Actual"].to_numpy(),
        combined_predictions["Predicted"].to_numpy(),
        combined_predictions["Probability"].to_numpy(),
    )

    pooled_df = pd.DataFrame([
        pooled_metrics
    ])

    pooled_df.to_csv(
        OUTPUT_DIR / "pooled_metrics.csv",
        index=False,
    )

    combined_predictions.to_csv(
        OUTPUT_DIR / "all_test_predictions.csv",
        index=False,
    )

    print("\nPooled out-of-fold metrics:")
    for metric_name, value in pooled_metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"  {metric_name:<15}: {value:.4f}")
        else:
            print(f"  {metric_name:<15}: {value}")

    # ========================================================
    # 11. COMPARISON CHART
    # ========================================================

    save_metrics_comparison(
        metrics_df,
        OUTPUT_DIR,
    )

    # ========================================================
    # 12. TEXT REPORT
    # ========================================================

    report_path = OUTPUT_DIR / "evaluation_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:

        file.write(
            "MLP GENETIC ALGORITHM - TEST EVALUATION REPORT\n"
        )
        file.write("=" * 65 + "\n\n")

        file.write(f"Experiment: {EXPERIMENT_NAME}\n")
        file.write(f"Device: {DEVICE}\n")
        file.write(f"Number of folds: {N_FOLDS}\n")
        file.write(f"Total test samples: {len(combined_predictions)}\n\n")

        file.write("MEAN AND STANDARD DEVIATION ACROSS FOLDS\n")
        file.write("-" * 65 + "\n")
        file.write(
            summary_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

        file.write("\n\nINDIVIDUAL FOLD RESULTS\n")
        file.write("-" * 65 + "\n")
        file.write(
            metrics_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

        file.write("\n\nPOOLED OUT-OF-FOLD RESULTS\n")
        file.write("-" * 65 + "\n")
        file.write(
            pooled_df.to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

        file.write("\n\nNOTES\n")
        file.write("-" * 65 + "\n")
        file.write(
            "1. Each model was evaluated on its corresponding "
            "untouched test fold.\n"
        )
        file.write(
            "2. Each model used its own threshold selected "
            "during genetic algorithm optimization.\n"
        )
        file.write(
            "3. No training or threshold optimization was "
            "performed during evaluation.\n"
        )
        file.write(
            "4. Mean and standard deviation summarize the "
            "individual fold metrics.\n"
        )
        file.write(
            "5. Pooled metrics were calculated by combining "
            "all five test-fold predictions.\n"
        )
        file.write(
            "6. PR_AUC represents average precision "
            "(area under the precision-recall curve summary).\n"
        )

    # ========================================================
    # 13. FINISHED
    # ========================================================

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print(f"\nResults saved in:\n{OUTPUT_DIR}")

    print("\nMain output files:")
    print("  fold_metrics.csv")
    print("  mean_std_metrics.csv")
    print("  pooled_metrics.csv")
    print("  all_test_predictions.csv")
    print("  metrics_comparison.png")
    print("  evaluation_report.txt")


if __name__ == "__main__":
    main()
