"""
inference.py
============
Command-line inference script for real-time network anomaly detection.

Loads trained models and preprocessing artifacts, applies them to new
network traffic samples, and outputs predictions with confidence scores
and SHAP-based explanations.

Supports:
  - Single sample prediction (from CSV row or JSON)
  - Batch prediction on a CSV file
  - Model selection: random_forest (default), cnn, autoencoder
  - Optional SHAP audit trail output per prediction

Usage:
    # Batch prediction on CSV file
    python src/inference.py --input data/sample_input.csv

    # Specify model
    python src/inference.py --input data/sample_input.csv --model cnn

    # Enable SHAP audit trail
    python src/inference.py --input data/sample_input.csv --explain

    # Output results to JSON
    python src/inference.py --input data/sample_input.csv --output results/predictions.json

Docker:
    docker run --rm -v $(pwd)/data:/app/data -v $(pwd)/models:/app/models \\
        nads:latest src/inference.py --input data/sample_input.csv
"""

import os
import sys
import json
import argparse
import logging
import warnings
from collections import Counter
import numpy as np
import pandas as pd
import joblib

# Suppress SHAP and TensorFlow warnings for cleaner inference output.
warnings.filterwarnings("ignore")

# Add project root to path so this script can be run directly or via Docker entrypoint.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocess import (
    CATEGORICAL_COLS,
    CLASS_LABELS,
    ATTACK_CATEGORY_MAP,
    NSL_KDD_COLUMNS,
)
from src.models import RandomForestModel, CNNModel, AutoencoderModel

# ── Configuration ──────────────────────────────────────────────────────────────
RANDOM_SEED = 42

# MODELS_DIR: directory where trained model files and preprocessing artifacts are stored.
#   All artifacts (scaler, selector, label_encoder, reference_columns, model weights)
#   must be present before running inference. Run src/train_supervised.py first.
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

np.random.seed(RANDOM_SEED)


# ── Preprocessing for Inference ────────────────────────────────────────────────

def load_preprocessing_artifacts() -> tuple:
    """
    Load fitted preprocessing artifacts saved during training.

    Returns:
        Tuple of (scaler, selector, label_encoder, feature_names)

    Raises:
        FileNotFoundError: If preprocessing artifacts are not found.
                           Run src/train_supervised.py first.
    """
    required_files = {
        "scaler": os.path.join(MODELS_DIR, "scaler.joblib"),
        "selector": os.path.join(MODELS_DIR, "selector.joblib"),
        "label_encoder": os.path.join(MODELS_DIR, "label_encoder.joblib"),
        "feature_names": os.path.join(MODELS_DIR, "feature_names.joblib"),
    }

    for name, path in required_files.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Preprocessing artifact not found: {path}\n"
                "Run src/train_supervised.py first to generate model artifacts."
            )

    scaler = joblib.load(required_files["scaler"])
    selector = joblib.load(required_files["selector"])
    label_encoder = joblib.load(required_files["label_encoder"])
    feature_names = joblib.load(required_files["feature_names"])

    logger.info("Preprocessing artifacts loaded from %s", MODELS_DIR)
    return scaler, selector, label_encoder, feature_names


def preprocess_input(
    df: pd.DataFrame,
    scaler,
    selector,
    reference_columns: list,
) -> np.ndarray:
    """
    Apply the same preprocessing pipeline used during training to new input data.

    Steps:
        1. One-hot encode categorical features
        2. Align columns to training feature space
        3. Apply fitted feature selector
        4. Apply fitted StandardScaler

    Args:
        df:                Raw input DataFrame (NSL-KDD format, no label column)
        scaler:            Fitted StandardScaler from training
        selector:          Fitted SelectKBest from training
        reference_columns: Column names from training (post one-hot encoding)

    Returns:
        Preprocessed feature matrix (n_samples, n_selected_features)
    """
    # Drop label and difficulty_level columns if present in the input.
    # These are metadata fields that must not be passed as features.
    df = df.drop(columns=["label", "difficulty_level"], errors="ignore")

    # One-hot encode categorical features to match the training column space.
    df_enc = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=float)

    # Align columns to the training reference space:
    #   - Add missing columns (unseen categories in this input) as 0
    #   - Drop extra columns (categories not seen during training)
    #   - Reorder to match training column order exactly
    for col in reference_columns:
        if col not in df_enc.columns:
            df_enc[col] = 0.0

    extra_cols = [c for c in df_enc.columns if c not in reference_columns]
    if extra_cols:
        df_enc = df_enc.drop(columns=extra_cols)

    df_enc = df_enc[reference_columns]

    X = df_enc.values.astype(np.float32)

    # Apply the same feature selector and scaler fitted during training.
    # Using transform() (not fit_transform()) is critical — we apply the
    # training statistics, not re-fit on the inference data.
    X_sel = selector.transform(X)
    X_scaled = scaler.transform(X_sel).astype(np.float32)

    return X_scaled


def load_input_file(input_path: str) -> pd.DataFrame:
    """
    Load input data from a CSV file.

    Accepts:
      - NSL-KDD format (41 columns, no header) — auto-detected
      - Pre-processed CSV with header

    Args:
        input_path: Path to input CSV file

    Returns:
        DataFrame with raw network traffic features

    Raises:
        FileNotFoundError: If input file does not exist
        ValueError: If file format cannot be determined
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Attempt to read with header first (handles pre-processed CSVs with named columns).
    df = pd.read_csv(input_path, low_memory=False)

    # Auto-detect raw NSL-KDD format: 41+ columns with numeric column names (0, 1, 2, ...).
    # Raw NSL-KDD files have no header row, so pandas assigns integer column names.
    if df.shape[1] >= 41 and all(str(c).isdigit() for c in df.columns[:5]):
        logger.info("Detected NSL-KDD format (no header) — applying column names.")
        df = pd.read_csv(input_path, header=None, names=NSL_KDD_COLUMNS)

    logger.info("Loaded %d samples from %s", len(df), input_path)
    return df


# ── Model Loading ──────────────────────────────────────────────────────────────

def load_model(model_type: str, n_features: int):
    """
    Load a trained model from disk.

    Args:
        model_type: One of 'random_forest', 'cnn', 'autoencoder'
        n_features: Number of input features (required for CNN/AE)

    Returns:
        Loaded model instance

    Raises:
        ValueError: If model_type is not recognized
        FileNotFoundError: If model file does not exist
    """
    if model_type == "random_forest":
        model = RandomForestModel()
        model.load()
        return model

    elif model_type == "cnn":
        model = CNNModel(n_features=n_features, n_classes=len(CLASS_LABELS))
        model.load()
        return model

    elif model_type == "autoencoder":
        model = AutoencoderModel(input_dim=n_features)
        model.load()
        return model

    else:
        raise ValueError(
            f"Unknown model type: '{model_type}'. "
            "Choose from: random_forest, cnn, autoencoder"
        )


# ── Prediction ─────────────────────────────────────────────────────────────────

def predict_batch(
    model,
    X: np.ndarray,
    model_type: str,
    label_encoder,
) -> tuple:
    """
    Run batch prediction on preprocessed feature matrix.

    Args:
        model:         Loaded model instance
        X:             Preprocessed feature matrix (n_samples, n_features)
        model_type:    'random_forest', 'cnn', or 'autoencoder'
        label_encoder: Fitted LabelEncoder for decoding integer labels

    Returns:
        Tuple of (predicted_labels, confidence_scores)
        - predicted_labels: List of string class labels
        - confidence_scores: List of confidence floats (probability or anomaly score)
    """
    if model_type in ("random_forest", "cnn"):
        y_pred_int = model.predict(X)
        y_proba = model.predict_proba(X)
        predicted_labels = label_encoder.inverse_transform(y_pred_int).tolist()
        confidence_scores = [float(y_proba[i, y_pred_int[i]]) for i in range(len(y_pred_int))]

    elif model_type == "autoencoder":
        y_pred_binary = model.predict(X)
        ae_scores = model.predict_score(X)
        predicted_labels = ["Normal" if p == 0 else "Anomaly" for p in y_pred_binary]
        # Normalize reconstruction error to [0, 1] as confidence
        score_norm = ae_scores / (model.threshold * 2 + 1e-9)
        confidence_scores = np.clip(score_norm, 0, 1).tolist()

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    return predicted_labels, confidence_scores


def generate_shap_audit_trail(
    model,
    model_type: str,
    X: np.ndarray,
    feature_names: list,
    max_samples: int = 5,
) -> list:
    """
    Generate SHAP-based audit trail for predictions.

    Returns a list of per-sample feature contribution dictionaries,
    suitable for inclusion in alert reports or SIEM integrations.

    Args:
        model:         Loaded model instance
        model_type:    'random_forest' or 'cnn'
        X:             Preprocessed feature matrix
        feature_names: List of feature name strings
        max_samples:   Maximum number of samples to explain

    Returns:
        List of dicts: [{feature: shap_value, ...}, ...]
    """
    import shap

    audit_trails = []
    n_explain = min(max_samples, len(X))

    if model_type == "random_forest":
        explainer = shap.TreeExplainer(model.model)
        shap_values = explainer.shap_values(X[:n_explain])
        y_pred = model.predict(X[:n_explain])

        for i in range(n_explain):
            pred_class = y_pred[i]
            sv = shap_values[pred_class][i]
            sorted_idx = np.argsort(np.abs(sv))[::-1][:10]
            trail = {
                "sample_index": i,
                "predicted_class": CLASS_LABELS[pred_class],
                "top_features": [
                    {
                        "feature": feature_names[j],
                        "value": float(X[i, j]),
                        "shap_impact": float(sv[j]),
                        "direction": "toward_attack" if sv[j] > 0 else "toward_normal",
                    }
                    for j in sorted_idx
                ],
            }
            audit_trails.append(trail)

    else:
        logger.warning(
            "SHAP audit trail for %s uses KernelExplainer — may be slow.", model_type
        )
        # For non-RF models, return feature values only (no SHAP)
        y_pred = model.predict(X[:n_explain])
        for i in range(n_explain):
            pred_label = CLASS_LABELS[y_pred[i]] if model_type == "cnn" else (
                "Normal" if y_pred[i] == 0 else "Anomaly"
            )
            trail = {
                "sample_index": i,
                "predicted_class": pred_label,
                "note": "SHAP audit trail requires random_forest model type.",
                "feature_values": {
                    feature_names[j]: float(X[i, j]) for j in range(len(feature_names))
                },
            }
            audit_trails.append(trail)

    return audit_trails


def format_results(
    predicted_labels: list,
    confidence_scores: list,
    model_type: str,
    audit_trails: list = None,
) -> list:
    """
    Format prediction results into a structured list of dictionaries.

    Args:
        predicted_labels:  List of predicted class label strings
        confidence_scores: List of confidence floats
        model_type:        Model type string
        audit_trails:      Optional list of SHAP audit trail dicts

    Returns:
        List of result dictionaries
    """
    results = []
    for i, (label, conf) in enumerate(zip(predicted_labels, confidence_scores)):
        result = {
            "sample_index": i,
            "model": model_type,
            "predicted_class": label,
            "confidence": round(conf, 4),
            "is_attack": label not in ("Normal",),
            "alert_level": _get_alert_level(label, conf),
        }
        if audit_trails and i < len(audit_trails):
            result["audit_trail"] = audit_trails[i]
        results.append(result)
    return results


def _get_alert_level(label: str, confidence: float) -> str:
    """
    Assign a SOC alert level based on predicted class and confidence.

    Alert level mapping aligns with standard SIEM severity tiers and
    DoD threat prioritization:

        CRITICAL: U2R (privilege escalation) or R2L (unauthorized remote access)
                  with high confidence — these represent the most dangerous
                  attack categories with direct impact on system integrity.
        HIGH:     DoS with high confidence — resource exhaustion attacks that
                  can disrupt mission-critical network services.
        MEDIUM:   Probe (reconnaissance) or any attack with moderate confidence
                  — may indicate early-stage intrusion or scanning activity.
        LOW:      Any attack with low confidence — warrants logging but not
                  immediate analyst action; may be a false positive.
        INFO:     Normal traffic — no action required.

    Confidence thresholds (0.7 for CRITICAL/HIGH, 0.5 for MEDIUM) were chosen
    to balance alert volume with detection sensitivity. Adjust TARGET_MAX_FPR
    in train_supervised.py to shift the operating point.

    Args:
        label:      Predicted class label string
        confidence: Prediction confidence float [0, 1]

    Returns:
        Alert level string: CRITICAL | HIGH | MEDIUM | LOW | INFO
    """
    if label == "Normal":
        return "INFO"
    elif label in ("U2R", "R2L") and confidence >= 0.7:
        return "CRITICAL"
    elif label == "DoS" and confidence >= 0.7:
        return "HIGH"
    elif confidence >= 0.5:
        return "MEDIUM"
    else:
        return "LOW"


# ── Main CLI ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Network Anomaly Detection System — Inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python src/inference.py --input data/sample_input.csv
  python src/inference.py --input data/sample_input.csv --model cnn
  python src/inference.py --input data/sample_input.csv --explain
  python src/inference.py --input data/sample_input.csv --output results/predictions.json
        """,
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path to input CSV file (NSL-KDD format)",
    )
    parser.add_argument(
        "--model", "-m",
        default="random_forest",
        choices=["random_forest", "cnn", "autoencoder"],
        help="Model to use for inference (default: random_forest)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output path for predictions JSON (default: print to stdout)",
    )
    parser.add_argument(
        "--explain", "-e",
        action="store_true",
        help="Generate SHAP audit trail for each prediction",
    )
    parser.add_argument(
        "--max-explain",
        type=int,
        default=5,
        help="Maximum number of samples to generate SHAP explanations for (default: 5)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    return parser.parse_args()


def main():
    """
    Main inference entry point.

    Steps:
        1. Parse CLI arguments
        2. Load preprocessing artifacts
        3. Load input data and preprocess
        4. Load specified model
        5. Run batch prediction
        6. Optionally generate SHAP audit trails
        7. Output results to stdout or file
    """
    args = parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    logger.info("=" * 60)
    logger.info("Network Anomaly Detection System — Inference")
    logger.info("Model: %s | Input: %s", args.model, args.input)
    logger.info("=" * 60)

    # ── 1. Load preprocessing artifacts ───────────────────────────────────────
    scaler, selector, label_encoder, feature_names = load_preprocessing_artifacts()

    # Load the full post-one-hot-encoding column list saved during training.
    # This is the complete set of columns BEFORE feature selection, required to
    # align unseen input DataFrames to the training column space at inference time.
    reference_columns_path = os.path.join(MODELS_DIR, "reference_columns.joblib")
    if os.path.exists(reference_columns_path):
        reference_columns = joblib.load(reference_columns_path)
    else:
        # Fallback: use selected feature names as a best-effort approximation.
        # WARNING: this will produce incorrect results if the input contains
        # categorical values not present in the selected feature set.
        # Always run train_supervised.py to generate reference_columns.joblib.
        logger.warning(
            "reference_columns.joblib not found. Column alignment may be incorrect. "
            "Run train_supervised.py to regenerate all artifacts."
        )
        reference_columns = feature_names

    # ── 2. Load and preprocess input ──────────────────────────────────────────
    df_input = load_input_file(args.input)
    X = preprocess_input(df_input, scaler, selector, reference_columns)
    logger.info("Preprocessed input shape: %s", X.shape)

    # ── 3. Load model ──────────────────────────────────────────────────────────
    n_features = X.shape[1]
    model = load_model(args.model, n_features)

    # ── 4. Run predictions ─────────────────────────────────────────────────────
    logger.info("Running inference on %d samples...", len(X))
    predicted_labels, confidence_scores = predict_batch(
        model, X, args.model, label_encoder
    )

    # ── 5. SHAP audit trails (optional) ───────────────────────────────────────
    audit_trails = None
    if args.explain:
        logger.info("Generating SHAP audit trails (max %d samples)...", args.max_explain)
        audit_trails = generate_shap_audit_trail(
            model, args.model, X, feature_names, max_samples=args.max_explain
        )

    # ── 6. Format and output results ──────────────────────────────────────────
    results = format_results(predicted_labels, confidence_scores, args.model, audit_trails)

    # Aggregate prediction and alert level counts for the summary report.
    label_counts = Counter(predicted_labels)
    alert_counts = Counter(r["alert_level"] for r in results)

    print("\n" + "=" * 60)
    print("  INFERENCE SUMMARY")
    print("=" * 60)
    print(f"  Total samples:   {len(results)}")
    print(f"  Model:           {args.model}")
    print()
    print("  Prediction breakdown:")
    for label, count in sorted(label_counts.items()):
        pct = 100 * count / len(results)
        print(f"    {label:<15} {count:>6}  ({pct:.1f}%)")
    print()
    print("  Alert levels:")
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW", "INFO"]:
        count = alert_counts.get(level, 0)
        if count > 0:
            print(f"    {level:<12} {count:>6}")
    print("=" * 60 + "\n")

    # Print first few predictions
    print("  Sample Predictions (first 10):")
    print(f"  {'#':<5} {'Predicted':<15} {'Confidence':<12} {'Alert Level':<12}")
    print("  " + "-" * 44)
    for r in results[:10]:
        print(
            f"  {r['sample_index']:<5} {r['predicted_class']:<15} "
            f"{r['confidence']:<12.4f} {r['alert_level']:<12}"
        )
    if len(results) > 10:
        print(f"  ... ({len(results) - 10} more samples)")
    print()

    # Print SHAP audit trail for first attack sample
    if args.explain and audit_trails:
        attack_trails = [t for t in audit_trails if t.get("predicted_class") != "Normal"]
        if attack_trails:
            trail = attack_trails[0]
            print("=" * 65)
            print("  SHAP AUDIT TRAIL — Sample", trail["sample_index"])
            print("=" * 65)
            print(f"  Predicted: {trail['predicted_class']}")
            if "top_features" in trail:
                print(f"  {'Feature':<35} {'Value':>10} {'SHAP Impact':>12}")
                print("  " + "-" * 60)
                for feat in trail["top_features"][:8]:
                    arrow = "▲" if feat["direction"] == "toward_attack" else "▼"
                    print(
                        f"  {feat['feature']:<35} {feat['value']:>10.4f} "
                        f"{feat['shap_impact']:>+10.4f}  {arrow}"
                    )
            print("=" * 65 + "\n")

    # ── 7. Save output ─────────────────────────────────────────────────────────
    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Predictions saved to %s", args.output)
    else:
        # Also save to default results location
        os.makedirs(RESULTS_DIR, exist_ok=True)
        default_output = os.path.join(RESULTS_DIR, "predictions.json")
        with open(default_output, "w") as f:
            json.dump(results, f, indent=2)
        logger.info("Predictions saved to %s", default_output)

    logger.info("Inference complete.")


if __name__ == "__main__":
    main()
