"""
deployment/inference_wrapper.py
================================
Lightweight inference wrapper for production deployment.

Provides a clean Python API around the trained NIDS models, suitable for:
  - Integration with SIEM platforms (Splunk, Elastic SIEM, IBM QRadar)
  - REST API backends (FastAPI, Flask)
  - Batch processing pipelines
  - Scheduled network traffic analysis jobs

Design decisions:
  - Lazy loading: models are loaded on first predict() call, not at import time.
    This avoids slow startup in environments where the wrapper is imported but
    not immediately used (e.g., web server workers that handle non-NIDS routes).
  - Thread safety: a threading.Lock guards the lazy-load block using the
    double-checked locking pattern, allowing concurrent requests after the
    first load completes without serializing every prediction.
  - Singleton convenience: get_default_engine() provides a module-level
    singleton for scripts that call predict() repeatedly without managing
    engine lifecycle manually.

Usage:
    from deployment.inference_wrapper import NISDInferenceEngine

    engine = NISDInferenceEngine(model_type='random_forest')
    result = engine.predict_single(feature_dict)
    results = engine.predict_batch(df)
"""

import os
import sys
import logging
import threading
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocess import CATEGORICAL_COLS, CLASS_LABELS, NSL_KDD_COLUMNS
from src.models import RandomForestModel, CNNModel, AutoencoderModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class NISDInferenceEngine:
    """
    Thread-safe inference engine for the Network Intrusion Detection System.

    Loads and caches trained models and preprocessing artifacts on first use.
    Subsequent calls reuse the cached objects — suitable for long-running
    server processes handling high-throughput network traffic analysis.

    Attributes:
        model_type:      Active model ('random_forest', 'cnn', 'autoencoder')
        _model:          Cached model instance (None until first predict call)
        _scaler:         Fitted StandardScaler (loaded from models/scaler.joblib)
        _selector:       Fitted SelectKBest feature selector
        _label_enc:      Fitted LabelEncoder
        _feature_names:  List of selected feature names (post feature selection)
        _ref_cols:       Full column list post one-hot encoding (pre selection)
        _lock:           Threading lock for thread-safe lazy loading
    """

    def __init__(self, model_type: str = "random_forest"):
        """
        Initialize the inference engine.

        Args:
            model_type: Model to use — 'random_forest', 'cnn', or 'autoencoder'
        """
        if model_type not in ("random_forest", "cnn", "autoencoder"):
            raise ValueError(
                f"Invalid model_type: '{model_type}'. "
                "Choose from: random_forest, cnn, autoencoder"
            )
        self.model_type = model_type
        self._model = None
        self._scaler = None
        self._selector = None
        self._label_enc = None
        self._feature_names = None
        self._ref_cols = None
        self._lock = threading.Lock()
        logger.info("NISDInferenceEngine initialized (model_type=%s)", model_type)

    def _load_artifacts(self):
        """
        Lazy-load all model and preprocessing artifacts on first call.

        Uses the double-checked locking (DCL) pattern for thread safety:
          1. First check (outside lock): fast path for already-loaded state.
             The vast majority of calls hit this path with zero lock overhead.
          2. Acquire lock: only one thread proceeds to load at a time.
          3. Second check (inside lock): guards against a race where two
             threads both pass the first check before either acquires the lock.
             Without this second check, both threads would load the model,
             wasting memory and causing a race on self._model assignment.

        Raises:
            FileNotFoundError: If model or preprocessing artifacts are missing.
                               Run src/train_supervised.py first.
        """
        if self._model is not None:
            return

        with self._lock:
            if self._model is not None:
                return  # Another thread loaded while we waited for the lock

            logger.info("Loading preprocessing artifacts from %s...", MODELS_DIR)
            self._scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.joblib"))
            self._selector = joblib.load(os.path.join(MODELS_DIR, "selector.joblib"))
            self._label_enc = joblib.load(os.path.join(MODELS_DIR, "label_encoder.joblib"))
            self._feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.joblib"))

            ref_cols_path = os.path.join(MODELS_DIR, "reference_columns.joblib")
            if os.path.exists(ref_cols_path):
                # Full post-one-hot column list: used to align inference input
                # DataFrames to the training column space before feature selection.
                self._ref_cols = joblib.load(ref_cols_path)
            else:
                # Fallback to selected feature names if reference_columns.joblib
                # is missing. This may produce incorrect results for inputs with
                # categorical values not in the selected feature set.
                # Always run train_supervised.py to generate this artifact.
                logger.warning(
                    "reference_columns.joblib not found in %s. "
                    "Column alignment may be incorrect for categorical features. "
                    "Run src/train_supervised.py to regenerate.",
                    MODELS_DIR,
                )
                self._ref_cols = self._feature_names

            n_features = len(self._feature_names)

            logger.info("Loading model: %s...", self.model_type)
            if self.model_type == "random_forest":
                self._model = RandomForestModel()
                self._model.load()
            elif self.model_type == "cnn":
                self._model = CNNModel(n_features=n_features, n_classes=len(CLASS_LABELS))
                self._model.load()
            elif self.model_type == "autoencoder":
                self._model = AutoencoderModel(input_dim=n_features)
                self._model.load()

            logger.info("Inference engine ready.")

    def _preprocess(self, df: pd.DataFrame) -> np.ndarray:
        """
        Apply the full preprocessing pipeline to raw input DataFrame.

        Mirrors the pipeline in src/data_preprocess.py exactly:
          1. Drop metadata columns (label, difficulty_level)
          2. One-hot encode categorical features
          3. Align to training column space (add missing cols as 0, drop extras)
          4. Apply fitted SelectKBest feature selector (transform only)
          5. Apply fitted StandardScaler (transform only)

        Args:
            df: Raw network traffic DataFrame (NSL-KDD format)

        Returns:
            Preprocessed feature matrix (n_samples, n_selected_features)
        """
        df = df.drop(columns=["label", "difficulty_level"], errors="ignore")

        # One-hot encode categorical features to produce indicator columns.
        df_enc = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=float)

        # Align columns to the training reference space.
        # Missing columns (unseen categories) are filled with 0.
        # Extra columns (categories not in training) are dropped.
        for col in self._ref_cols:
            if col not in df_enc.columns:
                df_enc[col] = 0.0
        extra = [c for c in df_enc.columns if c not in self._ref_cols]
        if extra:
            df_enc = df_enc.drop(columns=extra)
        df_enc = df_enc[self._ref_cols]

        X = df_enc.values.astype(np.float32)
        # transform() applies training statistics — never fit_transform() at inference.
        X_sel = self._selector.transform(X)
        X_scaled = self._scaler.transform(X_sel).astype(np.float32)
        return X_scaled

    def predict_single(self, feature_dict: dict) -> dict:
        """
        Predict the class of a single network traffic sample.

        Args:
            feature_dict: Dictionary mapping NSL-KDD feature names to values.
                          Must include all 41 NSL-KDD features (excl. label).

        Returns:
            Dictionary with keys:
                - predicted_class (str): Attack category label
                - confidence (float): Prediction confidence [0, 1]
                - is_attack (bool): True if not Normal
                - alert_level (str): CRITICAL / HIGH / MEDIUM / LOW / INFO
                - model (str): Model type used

        Example:
            result = engine.predict_single({
                'duration': 0, 'protocol_type': 'tcp', 'service': 'http',
                'flag': 'SF', 'src_bytes': 215, 'dst_bytes': 45076, ...
            })
        """
        self._load_artifacts()
        df = pd.DataFrame([feature_dict])
        X = self._preprocess(df)
        results = self._run_inference(X)
        return results[0]

    def predict_batch(self, df: pd.DataFrame) -> list:
        """
        Predict classes for a batch of network traffic samples.

        Args:
            df: DataFrame with NSL-KDD format columns (no label column required)

        Returns:
            List of prediction dictionaries (one per row)
        """
        self._load_artifacts()
        X = self._preprocess(df)
        return self._run_inference(X)

    def _run_inference(self, X: np.ndarray) -> list:
        """
        Execute model inference and format results.

        For supervised models (RF, CNN): uses predict() for class labels and
        predict_proba() for confidence scores. Confidence = softmax probability
        of the predicted class.

        For the Autoencoder: uses predict() for binary labels (0=Normal, 1=Anomaly)
        and predict_score() for raw reconstruction errors. Confidence is the
        reconstruction error normalized by 2x the anomaly threshold, clipped to [0,1].
        Higher confidence = more anomalous.

        Args:
            X: Preprocessed feature matrix (n_samples, n_selected_features)

        Returns:
            List of result dictionaries, one per sample
        """
        results = []

        if self.model_type in ("random_forest", "cnn"):
            y_pred = self._model.predict(X)
            y_proba = self._model.predict_proba(X)
            for i in range(len(X)):
                cls_idx = y_pred[i]
                label = CLASS_LABELS[cls_idx]
                # Confidence = softmax probability assigned to the predicted class.
                conf = float(y_proba[i, cls_idx])
                results.append(self._format_result(i, label, conf))

        elif self.model_type == "autoencoder":
            y_pred_binary = self._model.predict(X)
            ae_scores = self._model.predict_score(X)
            # Normalize reconstruction error to [0, 1] using 2x threshold as the
            # upper bound. Scores above the threshold map to values > 0.5.
            score_norm = np.clip(ae_scores / (self._model.threshold * 2 + 1e-9), 0, 1)
            for i in range(len(X)):
                label = "Normal" if y_pred_binary[i] == 0 else "Anomaly"
                conf = float(score_norm[i])
                results.append(self._format_result(i, label, conf))

        return results

    def _format_result(self, idx: int, label: str, confidence: float) -> dict:
        """
        Format a single prediction result.

        Args:
            idx:        Sample index
            label:      Predicted class label
            confidence: Prediction confidence

        Returns:
            Formatted result dictionary
        """
        alert_level = self._get_alert_level(label, confidence)
        return {
            "sample_index": idx,
            "model": self.model_type,
            "predicted_class": label,
            "confidence": round(confidence, 4),
            "is_attack": label not in ("Normal",),
            "alert_level": alert_level,
        }

    @staticmethod
    def _get_alert_level(label: str, confidence: float) -> str:
        """
        Map predicted class and confidence to a SOC alert level.

        Alert levels align with standard SIEM severity tiers:
          CRITICAL: U2R/R2L with high confidence — privilege escalation or
                    unauthorized remote access; highest operational impact.
          HIGH:     DoS with high confidence — service disruption risk.
          MEDIUM:   Any attack with moderate confidence — warrants investigation.
          LOW:      Any attack with low confidence — log and monitor.
          INFO:     Normal traffic — no action required.

        Args:
            label:      Predicted class label
            confidence: Prediction confidence [0, 1]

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

    def get_model_info(self) -> dict:
        """
        Return metadata about the loaded model and preprocessing pipeline.

        Returns:
            Dictionary with model metadata
        """
        self._load_artifacts()
        return {
            "model_type": self.model_type,
            "n_features": len(self._feature_names),
            "feature_names": self._feature_names,
            "classes": CLASS_LABELS,
            "models_dir": MODELS_DIR,
        }


# ── Convenience functions ──────────────────────────────────────────────────────

# Module-level singleton engine and its lock.
# The singleton is created on first call to get_default_engine() and reused
# for all subsequent calls, avoiding repeated model loading overhead.
_default_engine = None
_engine_lock = threading.Lock()


def get_default_engine(model_type: str = "random_forest") -> NISDInferenceEngine:
    """
    Get or create a module-level singleton inference engine.

    Uses the same double-checked locking pattern as NISDInferenceEngine._load_artifacts()
    to ensure thread-safe singleton creation without serializing every call.

    Useful for scripts that call predict() repeatedly without managing
    engine lifecycle manually (e.g., a long-running batch processor).

    Args:
        model_type: Model type for the singleton engine.
                    Note: changing model_type after the singleton is created
                    has no effect — call NISDInferenceEngine() directly instead.

    Returns:
        Singleton NISDInferenceEngine instance
    """
    global _default_engine
    if _default_engine is None:
        with _engine_lock:
            if _default_engine is None:  # Second check inside lock (DCL pattern)
                _default_engine = NISDInferenceEngine(model_type=model_type)
    return _default_engine


def predict(feature_dict: dict, model_type: str = "random_forest") -> dict:
    """
    One-line prediction convenience function.

    Args:
        feature_dict: NSL-KDD feature dictionary
        model_type:   Model to use

    Returns:
        Prediction result dictionary
    """
    engine = get_default_engine(model_type)
    return engine.predict_single(feature_dict)


if __name__ == "__main__":
    # Smoke test with dummy data
    import json

    logger.info("Running inference wrapper smoke test...")
    engine = NISDInferenceEngine(model_type="random_forest")
    info = engine.get_model_info()
    logger.info("Model info: %s", json.dumps({k: v for k, v in info.items() if k != "feature_names"}, indent=2))
    logger.info("Inference wrapper ready for integration.")
