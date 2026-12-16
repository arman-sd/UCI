
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    fbeta_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# ------------------------------------------------------------
# Type your experiment directory name here.
# It must match the directory created by your GA script.
# Example: GA_P20_G30_CR0.8_MR0.2_EL2_E100_ES10_MD0.0001
# ------------------------------------------------------------

EXPERIMENT_NAME = (
    "GA_P20_G50_CR0.8_MR0.2_EL2_E100_ES10_MD0.0001"
)

# Input directories
MODEL_BASE_DIR = BASE_DIR / "03_genetic_algorithm"
TEST_DATA_DIR = BASE_DIR / "02_standard_scaling"

# Output directory
OUTPUT_DIR = (
    BASE_DIR
    / "04_auroc_evaluation.py_reports"
    / EXPERIMENT_NAME
)

N_FOLDS = 5

RANDOM_STATE = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# F2-score beta
F_BETA = 2.0

# Dataset columns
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

TARGET_COLUMN = "num"

FEATURE_COLUMNS = [
    column for column in COLUMN_NAMES
    if column != TARGET_COLUMN
]

INPUT_SIZE = len(FEATURE_COLUMNS)


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 3. MLP MODEL DEFINITION
# ============================================================

class MLP(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_layers,
        activation,
        dropout_rate
    ):

        super().__init__()

        layers = []

        previous_size = input_size

        for neurons in hidden_layers:

            layers.append(
                nn.Linear(previous_size, neurons)
            )

            if activation == "ReLU":
                layers.append(nn.ReLU())

            elif activation == "LeakyReLU":
                layers.append(nn.LeakyReLU(0.01))

            elif activation == "ELU":
                layers.append(nn.ELU())

            elif activation == "Tanh":
                layers.append(nn.Tanh())

            else:
                raise ValueError(
                    f"Unknown activation: {activation}"
                )

            if dropout_rate > 0:
                layers.append(
                    nn.Dropout(dropout_rate)
                )

            previous_size = neurons

        layers.append(
            nn.Linear(previous_size, 1)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# ============================================================
# 4. LOAD SAVED MODEL
# ============================================================

def load_model(fold_number):

    model_dir = (
        MODEL_BASE_DIR
        / f"fold_{fold_number}"
        / EXPERIMENT_NAME
    )

    checkpoint_path = model_dir / "best_model.pth"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model not found: {checkpoint_path}"
        )

    # These are your own saved checkpoints.
    # weights_only=False is required because the checkpoint
    # contains configuration metadata as well as tensors.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=False
        )
    except TypeError:
        # Compatibility with older PyTorch versions
        checkpoint = torch.load(
            checkpoint_path,
            map_location=DEVICE
        )

    architecture = checkpoint["architecture"]

    model = MLP(
        input_size=checkpoint["input_size"],
        hidden_layers=architecture["hidden_layers"],
        activation=architecture["activation"],
        dropout_rate=architecture["dropout"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    threshold = float(checkpoint["threshold"])

    return model, threshold, checkpoint


# ============================================================
# 5. LOAD TEST DATA
# ============================================================

def load_test_data(fold_number):

    test_path = (
        TEST_DATA_DIR
        / f"fold_{fold_number}"
        / f"test_fold_{fold_number}.csv"
    )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    df = pd.read_csv(
        test_path,
        header=None,
        names=COLUMN_NAMES
    )

    if df.isna().any().any():
        raise ValueError(
            f"Missing values found in fold {fold_number}."
        )

    X = df[FEATURE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    y = df[TARGET_COLUMN].to_numpy(
        dtype=np.int64
    )

    if not np.isin(y, [0, 1]).all():
        raise ValueError(
            f"Non-binary target found in fold {fold_number}."
        )

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"Both classes must be present in test fold {fold_number}."
        )

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    ).to(DEVICE)

    return X_tensor, y


# ============================================================
# 6. PREDICT PROBABILITIES
# ============================================================

def predict_probabilities(model, X):

    model.eval()

    with torch.no_grad():

        logits = model(X)

        probabilities = torch.sigmoid(logits)

    return probabilities.cpu().numpy().flatten()


# ============================================================
# 7. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    auc = roc_auc_score(
        y_true,
        probabilities
    )

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f2 = fbeta_score(
        y_true,
        predictions,
        beta=F_BETA,
        zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {
        "AUROC": auc,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Specificity": specificity,
        "F2_Score": f2,
        "Threshold": threshold,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn)
    }


# ============================================================
# 8. GENERATE ROC CURVE
# ============================================================

def save_roc_curve(y_true, probabilities, fold_number, auc):

    fpr, tpr, _ = roc_curve(
        y_true,
        probabilities
    )

    plt.figure(figsize=(8, 7))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"Fold {fold_number} (AUROC = {auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier (AUROC = 0.50)"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title(
        f"ROC Curve - Fold {fold_number}"
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"roc_curve_fold_{fold_number}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 9. GENERATE CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    probabilities,
    threshold,
    fold_number
):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    plt.figure(figsize=(7, 6))

    plt.imshow(
        cm,
        interpolation="nearest"
    )

    plt.title(
        f"Confusion Matrix - Fold {fold_number}"
    )

    plt.colorbar()

    plt.xticks(
        [0, 1],
        ["No Disease", "Disease"]
    )

    plt.yticks(
        [0, 1],
        ["No Disease", "Disease"]
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(2):
        for j in range(2):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] < cm.max() / 2 else "black",
                fontsize=14
            )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"confusion_matrix_fold_{fold_number}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 10. EVALUATE ALL FIVE FOLDS
# ============================================================

def main():

    print("=" * 65)
    print("FINAL MODEL EVALUATION")
    print("=" * 65)

    print(f"Experiment: {EXPERIMENT_NAME}")
    print(f"Device: {DEVICE}")

    all_results = []

    all_true_labels = []
    all_probabilities = []

    for fold in range(1, N_FOLDS + 1):

        print(f"\nEvaluating fold {fold}...")

        # Load model
        model, threshold, checkpoint = load_model(fold)

        # Load corresponding test data
        X_test, y_test = load_test_data(fold)

        # Predict probabilities
        probabilities = predict_probabilities(
            model,
            X_test
        )

        # Calculate metrics
        metrics = calculate_metrics(
            y_test,
            probabilities,
            threshold
        )

        metrics["Fold"] = fold
        metrics["Test_Samples"] = len(y_test)
        metrics["Architecture"] = str(
            checkpoint["architecture"]["hidden_layers"]
        )

        all_results.append(metrics)

        all_true_labels.extend(y_test.tolist())
        all_probabilities.extend(probabilities.tolist())

        # Save individual ROC curve
        save_roc_curve(
            y_test,
            probabilities,
            fold,
            metrics["AUROC"]
        )

        # Save individual confusion matrix
        save_confusion_matrix(
            y_test,
            probabilities,
            threshold,
            fold
        )

        # Save predictions
        prediction_df = pd.DataFrame({
            "Actual": y_test,
            "Predicted_Probability": probabilities,
            "Predicted_Class": (
                probabilities >= threshold
            ).astype(int)
        })

        prediction_df.to_csv(
            OUTPUT_DIR / f"predictions_fold_{fold}.csv",
            index=False
        )

        print(f"  AUROC: {metrics['AUROC']:.4f}")
        print(f"  F2-score: {metrics['F2_Score']:.4f}")
        print(f"  Accuracy: {metrics['Accuracy']:.4f}")
        print(f"  Threshold: {threshold:.4f}")

    # ========================================================
    # 11. OVERALL OUT-OF-FOLD EVALUATION
    # ========================================================

    results_df = pd.DataFrame(all_results)

    y_all = np.array(all_true_labels)
    probabilities_all = np.array(all_probabilities)

    pooled_auc = roc_auc_score(
        y_all,
        probabilities_all
    )

    fold_mean_auc = results_df["AUROC"].mean()
    fold_std_auc = results_df["AUROC"].std(ddof=1)

    fold_mean_f2 = results_df["F2_Score"].mean()
    fold_std_f2 = results_df["F2_Score"].std(ddof=1)

    # Save fold results
    results_df.to_csv(
        OUTPUT_DIR / "fold_evaluation_results.csv",
        index=False
    )

    # ========================================================
    # 12. COMBINED ROC CURVE
    # ========================================================

    plt.figure(figsize=(9, 8))

    for fold in range(1, N_FOLDS + 1):

        fold_df = pd.read_csv(
            OUTPUT_DIR / f"predictions_fold_{fold}.csv"
        )

        fpr, tpr, _ = roc_curve(
            fold_df["Actual"],
            fold_df["Predicted_Probability"]
        )

        auc = results_df.loc[
            results_df["Fold"] == fold,
            "AUROC"
        ].iloc[0]

        plt.plot(
            fpr,
            tpr,
            linewidth=1.5,
            label=f"Fold {fold} (AUC = {auc:.3f})"
        )

    # Pooled out-of-fold ROC curve
    pooled_fpr, pooled_tpr, _ = roc_curve(
        y_all,
        probabilities_all
    )

    plt.plot(
        pooled_fpr,
        pooled_tpr,
        linewidth=3,
        label=f"Pooled OOF (AUC = {pooled_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")

    plt.title(
        f"ROC Curves - {EXPERIMENT_NAME}"
    )

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "combined_roc_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ========================================================
    # 13. SAVE OVERALL REPORT
    # ========================================================

    with open(
        OUTPUT_DIR / "overall_evaluation_report.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("FINAL MODEL EVALUATION REPORT\n")
        file.write("=" * 65 + "\n\n")

        file.write(f"Experiment: {EXPERIMENT_NAME}\n")
        file.write(f"Device: {DEVICE}\n")
        file.write(f"Number of folds: {N_FOLDS}\n\n")

        file.write("FOLD RESULTS\n")
        file.write("-" * 65 + "\n")

        file.write(
            results_df.to_string(index=False)
        )

        file.write("\n\nOVERALL AUROC RESULTS\n")
        file.write("-" * 65 + "\n")

        file.write(
            f"Mean fold AUROC: {fold_mean_auc:.6f}\n"
        )

        file.write(
            f"Standard deviation: {fold_std_auc:.6f}\n"
        )

        file.write(
            f"Pooled out-of-fold AUROC: {pooled_auc:.6f}\n"
        )

        file.write("\nOVERALL F2 RESULTS\n")
        file.write("-" * 65 + "\n")

        file.write(
            f"Mean fold F2-score: {fold_mean_f2:.6f}\n"
        )

        file.write(
            f"Standard deviation: {fold_std_f2:.6f}\n"
        )

        file.write("\nMETHODOLOGICAL NOTES\n")
        file.write("-" * 65 + "\n")

        file.write(
            "Each model was evaluated on its corresponding "
            "held-out test fold.\n"
        )

        file.write(
            "AUROC was calculated using predicted probabilities.\n"
        )

        file.write(
            "F2-score and confusion matrices used the threshold "
            "saved with each GA model.\n"
        )

        file.write(
            "Pooled out-of-fold AUROC was calculated by combining "
            "predictions from all five test folds.\n"
        )

        file.write(
            "No test data was used for model training or "
            "hyperparameter optimization.\n"
        )

    # ========================================================
    # 14. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 65)
    print("FINAL EVALUATION RESULTS")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print("\nOVERALL AUROC")
    print(f"Mean: {fold_mean_auc:.4f}")
    print(f"Standard deviation: {fold_std_auc:.4f}")
    print(f"Pooled OOF AUROC: {pooled_auc:.4f}")

    print("\nOVERALL F2")
    print(f"Mean: {fold_mean_f2:.4f}")
    print(f"Standard deviation: {fold_std_f2:.4f}")

    print(f"\nReports saved in:\n{OUTPUT_DIR.resolve()}")

    print("\nEvaluation completed successfully.")


# ============================================================
# 15. EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
