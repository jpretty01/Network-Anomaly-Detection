"""
train_unsupervised.py
=====================
Training pipeline for the unsupervised Autoencoder anomaly detection model.

Trains exclusively on normal traffic samples to learn the manifold of
benign network behavior. Anomaly threshold is set at the 99th percentile
of reconstruction errors on held-out normal validation data.

Usage:
    python src/train_unsupervised.py

Prerequisites:
    Run src/train_supervised.py first (preprocessing artifacts must exist in models/)
    OR run this script standalone (it will re-run preprocessing).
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

# Add project root to path so this script can be run directly or imported as a module.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocess import load_and_preprocess, get_normal_train_data, CLASS_LABELS
from src.models import AutoencoderModel

# ── Configuration ──────────────────────────────────────────────────────────────
RANDOM_SEED = 42
AE_EPOCHS = 50
AE_BATCH_SIZE = 256

# AE_ENCODING_DIM: bottleneck layer size. 16 dimensions forces the encoder
#   to compress 25 input features into a compact latent representation,
#   making it harder to reconstruct out-of-distribution (attack) samples.
AE_ENCODING_DIM = 16

# AE_THRESHOLD_PERCENTILE: anomaly threshold is set at this percentile of
#   reconstruction errors on held-out normal validation data.
#   99th percentile → theoretical FPR ≈ 1% on normal traffic.
#   Lower values (e.g. 95) increase recall but also increase false positives.
AE_THRESHOLD_PERCENTILE = 99

# VAL_SIZE: fraction of normal training data held out for threshold calibration.
#   Using a separate validation set prevents the threshold from being overfit
#   to the training distribution.
VAL_SIZE = 0.15

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(RANDOM_SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def plot_reconstruction_error_distribution(
    normal_errors: np.ndarray,
    attack_errors: np.ndarray,
    threshold: float,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot the distribution of reconstruction errors for normal vs. attack traffic,
    with the anomaly detection threshold marked.

    This plot is a key diagnostic for understanding the separation between
    normal and anomalous traffic in reconstruction error space.

    Args:
        normal_errors: Reconstruction errors for normal test samples
        attack_errors: Reconstruction errors for attack test samples
        threshold:     Anomaly detection threshold value
        save_dir:      Directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Clip extreme outliers for visualization clarity.
    # Some attack samples produce very large reconstruction errors that would
    # compress the interesting region of the plot near the threshold.
    # We clip at max(5x threshold, 99th percentile of attack errors).
    p99_attack = np.percentile(attack_errors, 99)
    clip_max = max(threshold * 5, p99_attack)

    normal_clipped = np.clip(normal_errors, 0, clip_max)
    attack_clipped = np.clip(attack_errors, 0, clip_max)

    ax.hist(
        normal_clipped,
        bins=80,
        alpha=0.6,
        color="steelblue",
        label=f"Normal Traffic (n={len(normal_errors):,})",
        density=True,
    )
    ax.hist(
        attack_clipped,
        bins=80,
        alpha=0.6,
        color="coral",
        label=f"Attack Traffic (n={len(attack_errors):,})",
        density=True,
    )

    ax.axvline(
        threshold,
        color="darkred",
        linewidth=2.5,
        linestyle="--",
        label=f"Anomaly Threshold ({AE_THRESHOLD_PERCENTILE}th pct) = {threshold:.4f}",
    )

    ax.set_xlabel("Reconstruction Error (MSE)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(
        "Autoencoder Reconstruction Error Distribution\nNormal vs. Attack Traffic",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "autoencoder_threshold.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Reconstruction error distribution plot saved to %s", save_path)


def plot_ae_training_history(history: dict, save_dir: str = RESULTS_DIR):
    """
    Plot and save Autoencoder training/validation loss curves.

    Args:
        history:  Keras history dictionary
        save_dir: Directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(history.get("loss", []), label="Train Loss (MSE)", color="steelblue", lw=2)
    if "val_loss" in history:
        ax.plot(
            history["val_loss"],
            label="Val Loss (MSE)",
            color="coral",
            linestyle="--",
            lw=2,
        )

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Mean Squared Error", fontsize=12)
    ax.set_title("Autoencoder Training Loss", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "training_history_autoencoder.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Autoencoder training history saved to %s", save_path)


def evaluate_autoencoder_binary(
    ae_model: AutoencoderModel,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Evaluate Autoencoder as a binary anomaly detector (Normal vs. Anomaly).

    Computes accuracy, precision, recall, F1, and false positive rate.

    Args:
        ae_model: Trained AutoencoderModel
        X_test:   Test feature matrix
        y_test:   Integer-encoded multi-class test labels

    Returns:
        Dictionary of evaluation metrics
    """
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    )

    # Collapse the 5-class labels to binary: 0=Normal, 1=Anomaly (any attack).
    # The Autoencoder cannot distinguish between attack types — it only detects
    # deviation from the learned normal manifold.
    y_binary = (y_test != CLASS_LABELS.index("Normal")).astype(int)
    y_pred_binary = ae_model.predict(X_test)

    acc = accuracy_score(y_binary, y_pred_binary)
    prec = precision_score(y_binary, y_pred_binary, zero_division=0)
    rec = recall_score(y_binary, y_pred_binary, zero_division=0)
    f1 = f1_score(y_binary, y_pred_binary, zero_division=0)

    cm = confusion_matrix(y_binary, y_pred_binary)
    # cm.ravel() returns (TN, FP, FN, TP) for a 2x2 matrix.
    # Guard against degenerate cases where all predictions are one class,
    # which would produce a 1x1 confusion matrix that cannot be unpacked.
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    fpr = fp / (fp + tn + 1e-9)

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "false_positive_rate": fpr,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }

    logger.info("Autoencoder Binary Evaluation:")
    logger.info("  Accuracy:           %.4f", acc)
    logger.info("  Precision:          %.4f", prec)
    logger.info("  Recall:             %.4f", rec)
    logger.info("  F1-Score:           %.4f", f1)
    logger.info("  False Positive Rate: %.4f", fpr)

    return metrics


def main():
    """
    Main training pipeline for the Autoencoder anomaly detection model.

    Steps:
        1. Load and preprocess NSL-KDD data
        2. Extract normal-only training samples
        3. Split normal data into train/validation
        4. Build and train Autoencoder on normal traffic only
        5. Plot training loss curves
        6. Plot reconstruction error distributions (normal vs. attack)
        7. Evaluate on test set (binary: Normal vs. Anomaly)
        8. Save model and binary metrics
    """
    logger.info("Starting unsupervised (Autoencoder) training pipeline...")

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
    logger.info("Feature count: %d", n_features)

    # ── 2. Extract normal-only training samples ────────────────────────────────
    X_normal = get_normal_train_data(X_train_full, y_train_full)

    # ── 3. Split normal data into train/validation ─────────────────────────────
    X_normal_train, X_normal_val = train_test_split(
        X_normal,
        test_size=VAL_SIZE,
        random_state=RANDOM_SEED,
    )
    logger.info(
        "Normal train: %d | Normal val: %d",
        len(X_normal_train),
        len(X_normal_val),
    )

    # ── 4. Build and train Autoencoder ─────────────────────────────────────────
    ae_model = AutoencoderModel(
        input_dim=n_features,
        encoding_dim=AE_ENCODING_DIM,
        epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        threshold_percentile=AE_THRESHOLD_PERCENTILE,
    )
    ae_model.build()
    history = ae_model.train(X_normal_train, X_normal_val)

    # ── 5. Plot training history ───────────────────────────────────────────────
    plot_ae_training_history(history)

    # ── 6. Plot reconstruction error distributions ─────────────────────────────
    # Separate test samples by true label to compare error distributions.
    # Good separation between normal and attack error histograms indicates
    # the autoencoder has learned a tight normal manifold.
    normal_idx = np.where(y_test == CLASS_LABELS.index("Normal"))[0]
    attack_idx = np.where(y_test != CLASS_LABELS.index("Normal"))[0]

    normal_errors = ae_model.reconstruction_error(X_test[normal_idx])
    attack_errors = ae_model.reconstruction_error(X_test[attack_idx])

    plot_reconstruction_error_distribution(
        normal_errors, attack_errors, ae_model.threshold
    )

    # ── 7. Binary evaluation ───────────────────────────────────────────────────
    metrics = evaluate_autoencoder_binary(ae_model, X_test, y_test)

    # ── 8. Save model and metrics ───────────────────────────────────────────────────
    ae_model.save()

    # Persist binary metrics so evaluate.py can include the Autoencoder
    # in the cross-model comparison table without re-running inference.
    joblib.dump(metrics, os.path.join(MODELS_DIR, "ae_metrics.joblib"))

    logger.info("=" * 60)
    logger.info("Unsupervised training pipeline complete.")
    logger.info("Autoencoder saved to: %s", MODELS_DIR)
    logger.info("Threshold: %.6f", ae_model.threshold)
    logger.info("Run src/evaluate.py to generate full comparison metrics.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
