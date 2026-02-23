"""
train_supervised.py
===================
Training pipeline for supervised models:
  - Random Forest (multi-class, class_weight='balanced')
  - 1D CNN (multi-class, threshold tuning on validation PR curve)

Saves trained models to models/ directory.
Saves training curves and PR threshold plots to results/.

Usage:
    python src/train_supervised.py
"""

import os
import sys
import logging
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/Docker environments
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve, f1_score

# Add project root to path so this script can be run directly (python src/train_supervised.py)
# as well as imported as a module from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocess import load_and_preprocess, CLASS_LABELS
from src.models import RandomForestModel, CNNModel, build_baseline

# ── Configuration ──────────────────────────────────────────────────────────────
RANDOM_SEED = 42

# VAL_SIZE: 15% of training data is held out as a validation set.
#   Used for CNN EarlyStopping, ReduceLROnPlateau, and threshold tuning.
#   Not used during Random Forest training (RF is not gradient-based).
VAL_SIZE = 0.15

CNN_EPOCHS = 30
CNN_BATCH_SIZE = 256

# TARGET_MAX_FPR: upper bound on false positive rate during threshold search.
#   We scan the CNN PR curve and select the threshold that maximizes F1
#   subject to FPR ≤ TARGET_MAX_FPR. This enforces the false-positive
#   reduction requirement central to the DoD use case.
TARGET_MAX_FPR = 0.05

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(RANDOM_SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def tune_threshold_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    target_class: int = 0,
    max_fpr: float = TARGET_MAX_FPR,
) -> float:
    """
    Find the optimal decision threshold for a binary (OvR) classifier
    by maximizing F1 score on the validation PR curve while constraining FPR.

    For multi-class, this tunes the threshold for the Normal class (class 0)
    to minimize false positives (normal traffic flagged as attack).

    Args:
        y_true:       True integer labels
        y_proba:      Probability matrix (n_samples, n_classes)
        target_class: Class index to tune threshold for (0 = Normal)
        max_fpr:      Maximum acceptable false positive rate

    Returns:
        Optimal threshold float value
    """
    # Binary OvR: 1 if target_class, 0 otherwise
    y_binary = (y_true == target_class).astype(int)
    scores = y_proba[:, target_class]

    precision, recall, thresholds = precision_recall_curve(y_binary, scores)

    # Start from the default 0.5 threshold as a safe fallback.
    best_threshold = 0.5
    best_f1 = 0.0

    for i, threshold in enumerate(thresholds):
        # At each candidate threshold, compute binary predictions and FPR.
        # FPR = FP / (FP + TN): fraction of actual Normal samples incorrectly
        # flagged as attacks. We only accept thresholds where FPR ≤ max_fpr.
        y_pred_binary = (scores >= threshold).astype(int)
        tn = np.sum((y_pred_binary == 0) & (y_binary == 0))
        fp = np.sum((y_pred_binary == 1) & (y_binary == 0))
        fpr = fp / (fp + tn + 1e-9)  # 1e-9 prevents division by zero

        if fpr <= max_fpr:
            # Among all FPR-constrained thresholds, pick the one with highest F1.
            f1 = f1_score(y_binary, y_pred_binary, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold

    logger.info(
        "Optimal threshold for class %s (max FPR=%.2f): %.4f (F1=%.4f)",
        CLASS_LABELS[target_class],
        max_fpr,
        best_threshold,
        best_f1,
    )
    return float(best_threshold)


def plot_training_history(history: dict, model_name: str, save_dir: str = RESULTS_DIR):
    """
    Plot and save training/validation loss and accuracy curves.

    Args:
        history:    Keras history dictionary
        model_name: Name prefix for saved plot file
        save_dir:   Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{model_name} Training History", fontsize=14, fontweight="bold")

    # Loss curve
    axes[0].plot(history.get("loss", []), label="Train Loss", color="steelblue")
    if "val_loss" in history:
        axes[0].plot(history["val_loss"], label="Val Loss", color="coral", linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy curve
    axes[1].plot(history.get("accuracy", []), label="Train Accuracy", color="steelblue")
    if "val_accuracy" in history:
        axes[1].plot(history["val_accuracy"], label="Val Accuracy", color="coral", linestyle="--")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"training_history_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Training history plot saved to %s", save_path)


def plot_pr_threshold_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    optimal_threshold: float,
    model_name: str,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot Precision-Recall curve with the selected operating threshold marked.

    Args:
        y_true:             True integer labels
        y_proba:            Probability matrix (n_samples, n_classes)
        optimal_threshold:  Selected threshold value to mark on plot
        model_name:         Name prefix for saved plot file
        save_dir:           Directory to save plots
    """
    # Use Normal class (OvR) for PR curve
    y_binary = (y_true == 0).astype(int)
    scores = y_proba[:, 0]

    precision, recall, thresholds = precision_recall_curve(y_binary, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color="steelblue", lw=2, label="PR Curve (Normal vs. Rest)")

    # Mark the optimal threshold operating point
    if len(thresholds) > 0:
        idx = np.argmin(np.abs(thresholds - optimal_threshold))
        ax.scatter(
            recall[idx],
            precision[idx],
            color="red",
            s=100,
            zorder=5,
            label=f"Operating Point (threshold={optimal_threshold:.3f})",
        )

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title(f"{model_name} — Precision-Recall Curve (Normal Class)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    save_path = os.path.join(save_dir, f"pr_threshold_{model_name.lower().replace(' ', '_')}.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("PR threshold curve saved to %s", save_path)


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> RandomForestModel:
    """
    Train and save the Random Forest model.

    Args:
        X_train: Training feature matrix
        y_train: Integer-encoded training labels

    Returns:
        Trained RandomForestModel instance
    """
    logger.info("=" * 60)
    logger.info("TRAINING: Random Forest")
    logger.info("=" * 60)

    rf_model = RandomForestModel()
    rf_model.train(X_train, y_train)
    rf_model.save()

    logger.info("Random Forest training complete.")
    return rf_model


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weight_dict: dict,
    n_features: int,
) -> tuple:
    """
    Train and save the 1D CNN model with threshold tuning.

    Args:
        X_train:          Training feature matrix
        y_train:          Integer-encoded training labels
        X_val:            Validation feature matrix
        y_val:            Validation labels
        class_weight_dict: Class weight dictionary
        n_features:       Number of input features

    Returns:
        Tuple of (CNNModel, optimal_threshold)
    """
    logger.info("=" * 60)
    logger.info("TRAINING: 1D CNN")
    logger.info("=" * 60)

    cnn_model = CNNModel(
        n_features=n_features,
        n_classes=len(CLASS_LABELS),
        epochs=CNN_EPOCHS,
        batch_size=CNN_BATCH_SIZE,
    )
    cnn_model.build()
    history = cnn_model.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        class_weight=class_weight_dict,
    )

    # Plot training curves
    plot_training_history(history, "CNN")

    # Threshold tuning on validation set.
    # The CNN's default decision rule is argmax(softmax), which implicitly uses
    # a 0.5 threshold. We replace this with a threshold tuned to maximize F1
    # subject to FPR ≤ TARGET_MAX_FPR on the held-out validation set.
    logger.info("Tuning decision threshold on validation set...")
    val_proba = cnn_model.predict_proba(X_val)
    optimal_threshold = tune_threshold_pr_curve(y_val, val_proba, target_class=0)
    plot_pr_threshold_curve(y_val, val_proba, optimal_threshold, "CNN")

    # Save the tuned threshold as a .npy file alongside the model weights.
    # inference.py and evaluate.py load this file to apply the same operating
    # point at test time without re-running threshold search.
    cnn_model.save()
    threshold_path = os.path.join(MODELS_DIR, "cnn_threshold.npy")
    np.save(threshold_path, np.array([optimal_threshold]))
    logger.info("CNN threshold saved to %s", threshold_path)

    return cnn_model, optimal_threshold


def train_baseline(X_train: np.ndarray, y_train: np.ndarray):
    """
    Train and save the DummyClassifier baseline.

    Args:
        X_train: Training feature matrix
        y_train: Integer-encoded training labels

    Returns:
        Trained DummyClassifier instance
    """
    logger.info("=" * 60)
    logger.info("TRAINING: DummyClassifier Baseline")
    logger.info("=" * 60)

    baseline = build_baseline(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    baseline_path = os.path.join(MODELS_DIR, "baseline.joblib")
    joblib.dump(baseline, baseline_path)
    logger.info("Baseline saved to %s", baseline_path)
    return baseline


def main():
    """
    Main training pipeline for supervised models.

    Steps:
        1. Load and preprocess NSL-KDD data
        2. Split off validation set
        3. Train DummyClassifier baseline
        4. Train Random Forest
        5. Train 1D CNN with threshold tuning
    """
    logger.info("Starting supervised training pipeline...")

    # ── 1. Load and preprocess data ────────────────────────────────────────────
    (
        X_train_full,
        X_test,
        y_train_full,
        y_test,
        feature_names,
        scaler,
        selector,
        label_encoder,
        class_weight_dict,
    ) = load_and_preprocess()

    n_features = X_train_full.shape[1]
    logger.info("Feature count after selection: %d", n_features)
    logger.info("Classes: %s", CLASS_LABELS)

    # ── 2. Train/validation split ──────────────────────────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED,
        stratify=y_train_full,
    )
    logger.info(
        "Train: %d | Val: %d | Test: %d",
        len(X_train), len(X_val), len(X_test),
    )

    # Save all preprocessing artifacts needed for inference.
    # These objects must be identical to those used during training so that
    # new samples are transformed through the exact same pipeline.
    from src.data_preprocess import load_nslkdd, map_attack_categories, encode_features

    # Reconstruct the full post-one-hot-encoding column list (reference_columns).
    # This is the complete set of columns BEFORE feature selection, used at
    # inference time to align unseen input DataFrames to the training column space.
    # We re-derive it from the raw data rather than storing it during preprocessing
    # to keep load_and_preprocess() return signature clean.
    df_tr_raw, df_te_raw = load_nslkdd()
    df_tr_cat = map_attack_categories(df_tr_raw).drop(
        columns=["label", "difficulty_level"], errors="ignore"
    )
    df_te_cat = map_attack_categories(df_te_raw).drop(
        columns=["label", "difficulty_level"], errors="ignore"
    )
    df_tr_enc, _ = encode_features(df_tr_cat, df_te_cat)
    reference_columns = list(df_tr_enc.columns)

    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    joblib.dump(selector, os.path.join(MODELS_DIR, "selector.joblib"))
    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.joblib"))
    joblib.dump(feature_names, os.path.join(MODELS_DIR, "feature_names.joblib"))
    joblib.dump(reference_columns, os.path.join(MODELS_DIR, "reference_columns.joblib"))
    logger.info("Preprocessing artifacts saved to models/ (%d reference columns)", len(reference_columns))

    # ── 3. Train baseline ──────────────────────────────────────────────────────
    train_baseline(X_train, y_train)

    # ── 4. Train Random Forest ─────────────────────────────────────────────────
    rf_model = train_random_forest(X_train, y_train)

    # ── 5. Train CNN ───────────────────────────────────────────────────────────
    cnn_model, cnn_threshold = train_cnn(
        X_train, y_train,
        X_val, y_val,
        class_weight_dict,
        n_features,
    )

    logger.info("=" * 60)
    logger.info("Supervised training pipeline complete.")
    logger.info("Models saved to: %s", MODELS_DIR)
    logger.info("Run src/evaluate.py to generate metrics and plots.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
