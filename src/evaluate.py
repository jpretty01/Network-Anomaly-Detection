"""
evaluate.py
===========
Comprehensive evaluation pipeline for all trained models.

Generates:
  - Per-model classification reports (accuracy, precision, recall, F1, FPR)
  - Confusion matrices (normalized)
  - ROC curves (multi-class One-vs-Rest)
  - Precision-Recall curves
  - Per-attack-type performance breakdown
  - Adversarial robustness test (Gaussian noise perturbation)
  - Side-by-side model comparison table and bar chart

All plots saved to results/. All metrics printed to stdout.

Usage:
    python src/evaluate.py

Prerequisites:
    Run src/train_supervised.py and src/train_unsupervised.py first.
"""

import os
import sys
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    precision_recall_curve,
)
from sklearn.preprocessing import label_binarize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocess import load_and_preprocess, CLASS_LABELS
from src.models import RandomForestModel, CNNModel, AutoencoderModel

# ── Configuration ──────────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ADVERSARIAL_NOISE_LEVELS: Gaussian noise standard deviations (sigma) to test.
#   sigma=0.0 is the clean baseline. sigma=0.50 represents severe perturbation
#   (half a standard deviation of noise on already-normalized features).
#   These levels simulate feature-space evasion where an adversary adds small
#   statistical perturbations to network traffic to evade ML-based detection.
ADVERSARIAL_NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20, 0.50]

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(RANDOM_SEED)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Utility Functions ──────────────────────────────────────────────────────────

def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute macro-averaged False Positive Rate across all classes.

    FPR = FP / (FP + TN) — the fraction of actual negatives incorrectly
    classified as positive. Critical metric for SOC operational viability:
    a high FPR means analysts are flooded with false alerts, degrading trust
    in the system and increasing operator fatigue.

    For multi-class problems, FPR is computed per class using a One-vs-Rest
    decomposition of the confusion matrix, then macro-averaged.

    Args:
        y_true: True integer labels
        y_pred: Predicted integer labels

    Returns:
        Macro-averaged FPR float
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_LABELS))))
    fprs = []
    for i in range(len(CLASS_LABELS)):
        # For class i treated as the positive class:
        #   FP = sum of column i minus the true positive on the diagonal
        #        (all samples predicted as class i that are actually something else)
        #   TN = total samples minus row i sum minus column i sum plus diagonal
        #        (all samples correctly identified as NOT class i)
        fp = cm[:, i].sum() - cm[i, i]
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fpr = fp / (fp + tn + 1e-9)  # 1e-9 prevents division by zero
        fprs.append(fpr)
    return float(np.mean(fprs))


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict:
    """
    Compute and log a full set of classification metrics.

    Args:
        y_true:     True integer labels
        y_pred:     Predicted integer labels
        model_name: Name string for logging

    Returns:
        Dictionary of metric name → value
    """
    acc = accuracy_score(y_true, y_pred)
    # Weighted averaging weights each class's metric by its support (sample count),
    # giving a fair aggregate for imbalanced datasets like NSL-KDD.
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    fpr = compute_fpr(y_true, y_pred)

    logger.info("\n%s Metrics:", model_name)
    logger.info("  Accuracy:            %.4f", acc)
    logger.info("  Precision (weighted): %.4f", prec)
    logger.info("  Recall (weighted):    %.4f", rec)
    logger.info("  F1 (weighted):        %.4f", f1)
    logger.info("  False Positive Rate:  %.4f", fpr)
    logger.info("\n%s Classification Report:\n%s", model_name,
                classification_report(y_true, y_pred, target_names=CLASS_LABELS, zero_division=0))

    return {
        "model": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "false_positive_rate": fpr,
    }


# ── Plot Functions ─────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot and save a normalized confusion matrix heatmap.

    Args:
        y_true:     True integer labels
        y_pred:     Predicted integer labels
        model_name: Name prefix for saved file
        save_dir:   Directory to save the plot
    """
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_LABELS))))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=CLASS_LABELS,
        yticklabels=CLASS_LABELS,
        ax=ax,
        linewidths=0.5,
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"{model_name} — Normalized Confusion Matrix", fontsize=13, fontweight="bold")
    plt.tight_layout()

    fname = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    save_path = os.path.join(save_dir, fname)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Confusion matrix saved to %s", save_path)


def plot_roc_curves(
    models_proba: dict,
    y_test: np.ndarray,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot multi-class One-vs-Rest ROC curves for all models on one figure.

    Args:
        models_proba: Dict of {model_name: probability_matrix (n_samples, n_classes)}
                      For binary models (AE), provide shape (n_samples, 2)
        y_test:       True integer labels (multi-class)
        save_dir:     Directory to save the plot
    """
    n_classes = len(CLASS_LABELS)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    colors = ["steelblue", "coral", "seagreen", "purple"]
    fig, axes = plt.subplots(1, n_classes, figsize=(4 * n_classes, 5), sharey=True)
    fig.suptitle("ROC Curves — One-vs-Rest per Attack Class", fontsize=13, fontweight="bold")

    for cls_idx, cls_name in enumerate(CLASS_LABELS):
        ax = axes[cls_idx]
        for (model_name, proba), color in zip(models_proba.items(), colors):
            if proba.shape[1] > cls_idx:
                fpr_arr, tpr_arr, _ = roc_curve(y_bin[:, cls_idx], proba[:, cls_idx])
                roc_auc = auc(fpr_arr, tpr_arr)
                ax.plot(fpr_arr, tpr_arr, color=color, lw=1.8,
                        label=f"{model_name} (AUC={roc_auc:.3f})")

        ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        ax.set_xlabel("FPR", fontsize=10)
        if cls_idx == 0:
            ax.set_ylabel("TPR", fontsize=10)
        ax.set_title(cls_name, fontsize=11)
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(True, alpha=0.3)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])

    plt.tight_layout()
    save_path = os.path.join(save_dir, "roc_curve_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("ROC curves saved to %s", save_path)


def plot_pr_curves(
    models_proba: dict,
    y_test: np.ndarray,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot Precision-Recall curves for all models (macro-averaged OvR).

    Args:
        models_proba: Dict of {model_name: probability_matrix}
        y_test:       True integer labels
        save_dir:     Directory to save the plot
    """
    n_classes = len(CLASS_LABELS)
    y_bin = label_binarize(y_test, classes=list(range(n_classes)))

    colors = ["steelblue", "coral", "seagreen", "purple"]
    fig, ax = plt.subplots(figsize=(9, 7))

    for (model_name, proba), color in zip(models_proba.items(), colors):
        # Macro-average PR curve
        all_precision, all_recall = [], []
        for cls_idx in range(min(n_classes, proba.shape[1])):
            prec, rec, _ = precision_recall_curve(y_bin[:, cls_idx], proba[:, cls_idx])
            all_precision.append(prec)
            all_recall.append(rec)

        # Interpolate to common recall axis
        mean_recall = np.linspace(0, 1, 200)
        mean_precision = np.zeros_like(mean_recall)
        for prec, rec in zip(all_precision, all_recall):
            mean_precision += np.interp(mean_recall, rec[::-1], prec[::-1])
        mean_precision /= len(all_precision)

        pr_auc = auc(mean_recall, mean_precision)
        ax.plot(mean_recall, mean_precision, color=color, lw=2,
                label=f"{model_name} (AUC={pr_auc:.3f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves — Macro Average (All Classes)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    save_path = os.path.join(save_dir, "pr_curve_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("PR curves saved to %s", save_path)


def plot_metrics_comparison(metrics_list: list, save_dir: str = RESULTS_DIR):
    """
    Plot a grouped bar chart comparing all model metrics side-by-side.

    Args:
        metrics_list: List of metric dictionaries from compute_metrics()
        save_dir:     Directory to save the plot
    """
    df = pd.DataFrame(metrics_list)
    df = df.set_index("model")

    metric_cols = ["accuracy", "precision", "recall", "f1", "false_positive_rate"]
    display_names = ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    width = 0.15
    colors = ["steelblue", "coral", "seagreen", "gold", "orchid"]

    for i, (col, label, color) in enumerate(zip(metric_cols, display_names, colors)):
        offset = (i - len(metric_cols) / 2) * width + width / 2
        bars = ax.bar(x + offset, df[col].values, width, label=label, color=color, alpha=0.85)
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(df.index, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison — All Metrics", fontsize=13, fontweight="bold")
    ax.legend(fontsize=9, loc="upper right")
    ax.set_ylim([0, 1.15])
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "metrics_comparison_table.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Metrics comparison chart saved to %s", save_path)


def plot_per_attack_breakdown(
    y_true: np.ndarray,
    predictions: dict,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot per-attack-class F1 scores for all models as a grouped bar chart.

    Args:
        y_true:      True integer labels
        predictions: Dict of {model_name: predicted_label_array}
        save_dir:    Directory to save the plot
    """
    records = []
    for model_name, y_pred in predictions.items():
        for cls_idx, cls_name in enumerate(CLASS_LABELS):
            mask = y_true == cls_idx
            if mask.sum() == 0:
                continue
            f1 = f1_score(
                (y_true == cls_idx).astype(int),
                (y_pred == cls_idx).astype(int),
                zero_division=0,
            )
            records.append({"Model": model_name, "Attack Class": cls_name, "F1-Score": f1})

    df = pd.DataFrame(records)
    pivot = df.pivot(index="Attack Class", columns="Model", values="F1-Score")

    fig, ax = plt.subplots(figsize=(11, 6))
    pivot.plot(kind="bar", ax=ax, colormap="tab10", alpha=0.85, edgecolor="white")

    ax.set_xlabel("Attack Class", fontsize=12)
    ax.set_ylabel("F1-Score", fontsize=12)
    ax.set_title("Per-Attack-Class F1-Score Comparison", fontsize=13, fontweight="bold")
    ax.legend(title="Model", fontsize=9)
    ax.set_ylim([0, 1.1])
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=0)
    plt.tight_layout()

    save_path = os.path.join(save_dir, "per_attack_f1_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Per-attack F1 comparison saved to %s", save_path)


# ── Adversarial Robustness ─────────────────────────────────────────────────────

def adversarial_robustness_test(
    rf_model: RandomForestModel,
    cnn_model: CNNModel,
    ae_model: AutoencoderModel,
    X_test: np.ndarray,
    y_test: np.ndarray,
    noise_levels: list = ADVERSARIAL_NOISE_LEVELS,
    save_dir: str = RESULTS_DIR,
) -> pd.DataFrame:
    """
    Evaluate model robustness under Gaussian noise perturbation.

    Simulates feature-space evasion attacks where an adversary adds small
    perturbations to network traffic statistics to evade detection.

    Noise is applied as: X_noisy = X_test + N(0, sigma)

    Args:
        rf_model:     Trained RandomForestModel
        cnn_model:    Trained CNNModel
        ae_model:     Trained AutoencoderModel
        X_test:       Clean test feature matrix
        y_test:       True integer labels
        noise_levels: List of Gaussian noise standard deviations to test
        save_dir:     Directory to save the plot

    Returns:
        DataFrame with accuracy at each noise level for each model
    """
    logger.info("Running adversarial robustness test (Gaussian noise)...")

    # Collapse multi-class labels to binary for AE evaluation (Normal vs. Anomaly).
    y_binary = (y_test != CLASS_LABELS.index("Normal")).astype(int)

    results = []
    for sigma in noise_levels:
        if sigma == 0.0:
            # sigma=0 is the clean baseline — no noise added.
            X_noisy = X_test.copy()
        else:
            # Add independent Gaussian noise N(0, sigma) to each feature of each sample.
            # Features are already StandardScaler-normalized (mean=0, std=1), so
            # sigma=0.05 represents a perturbation of 5% of one standard deviation —
            # a realistic evasion budget for a sophisticated adversary.
            noise = np.random.normal(0, sigma, X_test.shape).astype(np.float32)
            X_noisy = X_test + noise

        rf_acc = accuracy_score(y_test, rf_model.predict(X_noisy))
        cnn_acc = accuracy_score(y_test, cnn_model.predict(X_noisy))

        ae_pred = ae_model.predict(X_noisy)
        ae_acc = accuracy_score(y_binary, ae_pred)

        results.append({
            "Noise σ": sigma,
            "Random Forest": rf_acc,
            "1D CNN": cnn_acc,
            "Autoencoder": ae_acc,
        })
        logger.info(
            "σ=%.2f → RF: %.4f | CNN: %.4f | AE: %.4f",
            sigma, rf_acc, cnn_acc, ae_acc,
        )

    df_results = pd.DataFrame(results)

    # Plot degradation curves
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = {"Random Forest": "steelblue", "1D CNN": "coral", "Autoencoder": "seagreen"}
    for model_name, color in colors.items():
        ax.plot(
            df_results["Noise σ"],
            df_results[model_name],
            marker="o",
            color=color,
            lw=2,
            label=model_name,
        )

    ax.set_xlabel("Gaussian Noise σ", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title(
        "Adversarial Robustness — Model Accuracy vs. Gaussian Noise",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0.5, 1.05])

    plt.tight_layout()
    save_path = os.path.join(save_dir, "adversarial_degradation.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Adversarial degradation plot saved to %s", save_path)

    return df_results


def plot_feature_importance_rf(
    rf_model: RandomForestModel,
    feature_names: list,
    top_n: int = 25,
    save_dir: str = RESULTS_DIR,
):
    """
    Plot top-N Random Forest feature importances as a horizontal bar chart.

    Args:
        rf_model:      Trained RandomForestModel
        feature_names: List of feature name strings
        top_n:         Number of top features to display
        save_dir:      Directory to save the plot
    """
    importances = rf_model.get_feature_importances()
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    ax.barh(range(top_n), top_importances[::-1], color=colors[::-1], edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1], fontsize=9)
    ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=11)
    ax.set_title(f"Random Forest — Top {top_n} Feature Importances", fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(save_dir, "feature_importance_rf.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Feature importance plot saved to %s", save_path)


# ── Main Evaluation Pipeline ───────────────────────────────────────────────────

def main():
    """
    Full evaluation pipeline.

    Loads all trained models, runs evaluation on the test set,
    generates all plots, and prints a final comparison table.
    """
    logger.info("Starting evaluation pipeline...")

    # ── 1. Load preprocessed data ──────────────────────────────────────────────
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

    n_features = X_test.shape[1]

    # ── 2. Load trained models ─────────────────────────────────────────────────
    logger.info("Loading trained models...")

    baseline = joblib.load(os.path.join(MODELS_DIR, "baseline.joblib"))

    rf_model = RandomForestModel()
    rf_model.load()

    cnn_model = CNNModel(n_features=n_features, n_classes=len(CLASS_LABELS))
    cnn_model.load()

    ae_model = AutoencoderModel(input_dim=n_features)
    ae_model.load()

    # ── 3. Generate predictions ────────────────────────────────────────────────
    logger.info("Generating predictions...")

    y_pred_baseline = baseline.predict(X_test)
    y_pred_rf = rf_model.predict(X_test)
    y_pred_cnn = cnn_model.predict(X_test)

    # The Autoencoder produces binary predictions (0=Normal, 1=Anomaly).
    # It cannot distinguish between attack types — only deviation from normal.
    # For fair cross-model comparison, AE metrics are computed in binary space.
    y_pred_ae_binary = ae_model.predict(X_test)
    # Map binary AE predictions into multi-class index space for confusion matrix
    # plotting: 0=Normal, 1=DoS (used as a proxy label for any detected anomaly).
    # This is a visualization convenience only — AE metrics are computed separately.
    y_pred_ae_mc = np.where(y_pred_ae_binary == 0, 0, 1)

    # ── 4. Compute metrics ─────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 60)

    metrics_baseline = compute_metrics(y_test, y_pred_baseline, "DummyClassifier")
    metrics_rf = compute_metrics(y_test, y_pred_rf, "Random Forest")
    metrics_cnn = compute_metrics(y_test, y_pred_cnn, "1D CNN")

    # AE binary evaluation
    y_binary_test = (y_test != CLASS_LABELS.index("Normal")).astype(int)
    from sklearn.metrics import accuracy_score as acc_score
    ae_acc = acc_score(y_binary_test, y_pred_ae_binary)
    ae_prec = precision_score(y_binary_test, y_pred_ae_binary, zero_division=0)
    ae_rec = recall_score(y_binary_test, y_pred_ae_binary, zero_division=0)
    ae_f1 = f1_score(y_binary_test, y_pred_ae_binary, zero_division=0)
    ae_cm = confusion_matrix(y_binary_test, y_pred_ae_binary)
    ae_tn, ae_fp = ae_cm[0, 0], ae_cm[0, 1]
    ae_fpr = ae_fp / (ae_fp + ae_tn + 1e-9)

    metrics_ae = {
        "model": "Autoencoder",
        "accuracy": ae_acc,
        "precision": ae_prec,
        "recall": ae_rec,
        "f1": ae_f1,
        "false_positive_rate": ae_fpr,
    }
    logger.info("\nAutoencoder (Binary) Metrics:")
    for k, v in metrics_ae.items():
        if k != "model":
            logger.info("  %-25s %.4f", k, v)

    all_metrics = [metrics_baseline, metrics_rf, metrics_cnn, metrics_ae]

    # ── 5. Print comparison table ──────────────────────────────────────────────
    df_metrics = pd.DataFrame(all_metrics).set_index("model")
    df_metrics.columns = ["Accuracy", "Precision", "Recall", "F1-Score", "FPR"]
    # Format all numeric cells to 4 decimal places for the comparison table.
    # Note: pandas >= 2.1 deprecates applymap() in favor of map(); both work here.
    df_metrics = df_metrics.applymap(lambda x: f"{x:.4f}")

    logger.info("\n" + "=" * 60)
    logger.info("MODEL COMPARISON TABLE")
    logger.info("=" * 60)
    logger.info("\n%s", df_metrics.to_string())

    # Save metrics CSV
    df_metrics.to_csv(os.path.join(RESULTS_DIR, "metrics_comparison.csv"))
    logger.info("Metrics CSV saved to results/metrics_comparison.csv")

    # ── 6. Confusion matrices ──────────────────────────────────────────────────
    plot_confusion_matrix(y_test, y_pred_baseline, "DummyClassifier")
    plot_confusion_matrix(y_test, y_pred_rf, "Random_Forest")
    plot_confusion_matrix(y_test, y_pred_cnn, "CNN")

    # ── 7. ROC and PR curves ───────────────────────────────────────────────────
    rf_proba = rf_model.predict_proba(X_test)
    cnn_proba = cnn_model.predict_proba(X_test)

    # The Autoencoder does not produce class probabilities — only a scalar
    # reconstruction error (anomaly score). To include it in ROC/PR curve plots
    # alongside the supervised models, we construct pseudo-probabilities by
    # min-max normalizing the reconstruction error to [0, 1].
    ae_scores = ae_model.predict_score(X_test)
    ae_score_norm = (ae_scores - ae_scores.min()) / (ae_scores.max() - ae_scores.min() + 1e-9)
    # Expand to n_classes shape for the multi-class ROC plotting function.
    # Only the Normal (col 0) and DoS (col 1) columns carry meaningful signal;
    # remaining columns are zero (AE cannot discriminate attack subtypes).
    ae_proba_mc = np.zeros((len(X_test), len(CLASS_LABELS)))
    ae_proba_mc[:, 0] = 1 - ae_score_norm   # Higher score → less likely Normal
    ae_proba_mc[:, 1] = ae_score_norm        # Higher score → more likely anomalous

    models_proba = {
        "Random Forest": rf_proba,
        "1D CNN": cnn_proba,
        "Autoencoder": ae_proba_mc,
    }

    plot_roc_curves(models_proba, y_test)
    plot_pr_curves(models_proba, y_test)

    # ── 8. Feature importance ──────────────────────────────────────────────────
    plot_feature_importance_rf(rf_model, feature_names)

    # ── 9. Per-attack breakdown ────────────────────────────────────────────────
    predictions_mc = {
        "DummyClassifier": y_pred_baseline,
        "Random Forest": y_pred_rf,
        "1D CNN": y_pred_cnn,
    }
    plot_per_attack_breakdown(y_test, predictions_mc)

    # ── 10. Metrics comparison bar chart ──────────────────────────────────────
    plot_metrics_comparison(all_metrics)

    # ── 11. Adversarial robustness test ───────────────────────────────────────
    adv_results = adversarial_robustness_test(rf_model, cnn_model, ae_model, X_test, y_test)
    logger.info("\nAdversarial Robustness Results:\n%s", adv_results.to_string(index=False))
    adv_results.to_csv(os.path.join(RESULTS_DIR, "adversarial_robustness.csv"), index=False)

    logger.info("=" * 60)
    logger.info("Evaluation complete. All plots saved to: %s", RESULTS_DIR)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
