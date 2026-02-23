"""
models.py
=========
Model definitions for the Network Anomaly Detection System.

Defines three model classes:
  - RandomForestModel:  Scikit-learn RandomForestClassifier wrapper
  - CNNModel:           1D Convolutional Neural Network (TensorFlow/Keras)
  - AutoencoderModel:   Dense Autoencoder for unsupervised anomaly detection

All models expose a consistent interface:
    build() → model instance
    train() → trained model + history
    predict() → predictions
    save() / load() → persistence

GPU Note:
    TensorFlow will automatically use GPU if available.
    To force CPU-only: set USE_GPU = False below.
    For explicit GPU config: tf.config.set_visible_devices([], 'GPU')
"""

import os
import logging
import numpy as np
import joblib
import tensorflow as tf
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

# ── Configuration ──────────────────────────────────────────────────────────────
RANDOM_SEED = 42

# USE_GPU: set to False to force TensorFlow to use CPU only.
#   Useful on machines without a CUDA-capable GPU or when running in Docker
#   without the nvidia-docker runtime. The project is designed to run fully
#   on CPU — GPU provides a ~3-5x speedup for the CNN and Autoencoder.
USE_GPU = True

# Random Forest hyperparameters.
#   RF_N_ESTIMATORS = 200: enough trees for stable feature importance estimates
#     while remaining trainable in <2 minutes on a standard laptop.
#   RF_MAX_DEPTH = None: fully grown trees maximize individual tree accuracy;
#     variance is controlled by the ensemble averaging, not depth limiting.
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = None      # None = fully grown trees (bagging controls variance)
RF_MIN_SAMPLES_SPLIT = 2

# CNN hyperparameters.
#   CNN_EPOCHS = 30: upper bound; EarlyStopping typically halts at 15-20 epochs.
#   CNN_BATCH_SIZE = 256: balances gradient noise and memory usage on CPU.
#   CNN_LEARNING_RATE = 1e-3: Adam default; ReduceLROnPlateau will decay it.
CNN_EPOCHS = 30
CNN_BATCH_SIZE = 256
CNN_LEARNING_RATE = 1e-3

# Autoencoder hyperparameters.
#   AE_EPOCHS = 50: more epochs than CNN because reconstruction loss converges
#     more slowly than classification loss.
AE_EPOCHS = 50
AE_BATCH_SIZE = 256
AE_LEARNING_RATE = 1e-3

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Suppress TensorFlow C++ backend info/warning messages (levels 0-2).
# Level 2 suppresses INFO and WARNING; only ERROR messages are shown.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

if not USE_GPU:
    # Hide all GPU devices from TensorFlow, forcing CPU-only execution.
    # This must be called before any TF operations are performed.
    tf.config.set_visible_devices([], "GPU")
    logger.info("GPU disabled — running TensorFlow on CPU.")

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

os.makedirs(MODELS_DIR, exist_ok=True)


# ── Baseline ───────────────────────────────────────────────────────────────────

def build_baseline(strategy: str = "most_frequent") -> DummyClassifier:
    """
    Build a DummyClassifier baseline for benchmarking.

    The baseline establishes a performance floor — any useful model must
    significantly outperform it. 'most_frequent' always predicts the majority
    class (Normal), which is a realistic naive strategy for imbalanced data
    and makes false positive rate comparison meaningful.

    Args:
        strategy: DummyClassifier strategy ('most_frequent', 'stratified', 'uniform')

    Returns:
        Unfitted DummyClassifier instance
    """
    return DummyClassifier(strategy=strategy, random_state=RANDOM_SEED)


# ── Random Forest ──────────────────────────────────────────────────────────────

class RandomForestModel:
    """
    Random Forest classifier for multi-class network intrusion detection.

    Wraps sklearn RandomForestClassifier with save/load and probability
    prediction support for threshold tuning and SHAP explainability.
    """

    def __init__(
        self,
        n_estimators: int = RF_N_ESTIMATORS,
        max_depth: int = RF_MAX_DEPTH,
        min_samples_split: int = RF_MIN_SAMPLES_SPLIT,
        class_weight: str = "balanced",
        n_jobs: int = -1,
        random_state: int = RANDOM_SEED,
    ):
        """
        Initialize Random Forest model.

        Args:
            n_estimators:      Number of trees in the forest
            max_depth:         Maximum tree depth (None = unlimited)
            min_samples_split: Minimum samples required to split a node
            class_weight:      'balanced' adjusts weights inversely to class frequency
            n_jobs:            Parallel jobs (-1 = all available cores)
            random_state:      Random seed for reproducibility
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            class_weight=class_weight,
            n_jobs=n_jobs,
            random_state=random_state,
            verbose=0,
        )
        self.is_trained = False
        logger.info(
            "RandomForestModel initialized: %d estimators, class_weight=%s",
            n_estimators,
            class_weight,
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "RandomForestModel":
        """
        Fit the Random Forest on training data.

        Args:
            X_train: Training feature matrix (n_samples, n_features)
            y_train: Integer-encoded class labels

        Returns:
            self (for method chaining)
        """
        logger.info("Training Random Forest on %d samples...", len(X_train))
        self.model.fit(X_train, y_train)
        self.is_trained = True
        logger.info("Random Forest training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Integer class label array
        """
        self._check_trained()
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Probability matrix (n_samples, n_classes)
        """
        self._check_trained()
        return self.model.predict_proba(X)

    def get_feature_importances(self) -> np.ndarray:
        """
        Return mean decrease in impurity feature importances.

        Returns:
            Array of feature importance scores (n_features,)
        """
        self._check_trained()
        return self.model.feature_importances_

    def save(self, path: str = None) -> str:
        """
        Serialize model to disk using joblib.

        Args:
            path: Output file path (default: models/random_forest.joblib)

        Returns:
            Path where model was saved
        """
        self._check_trained()
        if path is None:
            path = os.path.join(MODELS_DIR, "random_forest.joblib")
        joblib.dump(self.model, path)
        logger.info("Random Forest saved to %s", path)
        return path

    def load(self, path: str = None) -> "RandomForestModel":
        """
        Load a serialized model from disk.

        Args:
            path: Model file path (default: models/random_forest.joblib)

        Returns:
            self (for method chaining)
        """
        if path is None:
            path = os.path.join(MODELS_DIR, "random_forest.joblib")
        self.model = joblib.load(path)
        self.is_trained = True
        logger.info("Random Forest loaded from %s", path)
        return self

    def _check_trained(self):
        """
        Guard against calling predict/save on an untrained model.

        Raises:
            RuntimeError: If train() has not been called successfully.
        """
        if not self.is_trained:
            raise RuntimeError("Model has not been trained. Call train() first.")


# ── 1D CNN ─────────────────────────────────────────────────────────────────────

class CNNModel:
    """
    1D Convolutional Neural Network for multi-class network intrusion detection.

    Architecture:
        Input (n_features, 1)
        → Conv1D(64, kernel=3, relu) → MaxPooling1D(2)
        → Conv1D(128, kernel=3, relu) → MaxPooling1D(2)
        → Flatten → Dense(64, relu) → Dropout(0.3)
        → Dense(n_classes, softmax)

    Input is reshaped to (samples, n_features, 1) to treat the feature
    vector as a 1D signal for convolutional processing. Conv1D with
    kernel_size=3 learns local patterns across adjacent features —
    analogous to detecting co-occurring network traffic signatures.
    padding='same' preserves the temporal dimension through pooling layers.
    """

    def __init__(
        self,
        n_features: int = 25,
        n_classes: int = 5,
        learning_rate: float = CNN_LEARNING_RATE,
        epochs: int = CNN_EPOCHS,
        batch_size: int = CNN_BATCH_SIZE,
    ):
        """
        Initialize CNN model.

        Args:
            n_features:    Number of input features (after feature selection)
            n_classes:     Number of output classes
            learning_rate: Adam optimizer learning rate
            epochs:        Training epochs
            batch_size:    Mini-batch size
        """
        self.n_features = n_features
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.is_trained = False
        logger.info(
            "CNNModel initialized: %d features, %d classes, %d epochs",
            n_features,
            n_classes,
            epochs,
        )

    def build(self) -> tf.keras.Model:
        """
        Construct and compile the 1D CNN architecture.

        Returns:
            Compiled Keras model
        """
        inputs = tf.keras.Input(shape=(self.n_features, 1), name="input")

        x = tf.keras.layers.Conv1D(64, kernel_size=3, activation="relu", padding="same")(inputs)
        x = tf.keras.layers.MaxPooling1D(pool_size=2, padding="same")(x)

        x = tf.keras.layers.Conv1D(128, kernel_size=3, activation="relu", padding="same")(x)
        x = tf.keras.layers.MaxPooling1D(pool_size=2, padding="same")(x)

        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.3)(x)

        outputs = tf.keras.layers.Dense(self.n_classes, activation="softmax", name="output")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="1D_CNN_NIDS")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.summary(print_fn=logger.info)
        self.model = model
        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        class_weight: dict = None,
    ) -> dict:
        """
        Train the CNN model.

        Args:
            X_train:      Training features (n_samples, n_features)
            y_train:      Integer-encoded training labels
            X_val:        Validation features (optional)
            y_val:        Validation labels (optional)
            class_weight: Class weight dictionary for imbalanced training

        Returns:
            Keras training history dictionary
        """
        if self.model is None:
            self.build()

        # Reshape flat feature vectors to (samples, n_features, 1) so that
        # Conv1D treats each feature as a position in a 1D sequence.
        X_train_3d = X_train.reshape(-1, self.n_features, 1)

        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_3d = X_val.reshape(-1, self.n_features, 1)
            validation_data = (X_val_3d, y_val)

        callbacks = [
            # EarlyStopping: halt training when val_loss stops improving.
            # restore_best_weights=True ensures we keep the epoch with the
            # lowest validation loss, not the final (potentially overfit) epoch.
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if validation_data else "loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            # ReduceLROnPlateau: halve the learning rate when val_loss plateaus.
            # Helps escape local minima without manual learning rate scheduling.
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if validation_data else "loss",
                factor=0.5,
                patience=3,
                verbose=1,
            ),
        ]

        logger.info("Training CNN on %d samples for up to %d epochs...", len(X_train), self.epochs)
        history = self.model.fit(
            X_train_3d,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        self.history = history.history
        self.is_trained = True
        logger.info("CNN training complete.")
        return self.history

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels (argmax of softmax output).

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Integer class label array
        """
        self._check_trained()
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Probability matrix (n_samples, n_classes)
        """
        self._check_trained()
        X_3d = X.reshape(-1, self.n_features, 1)
        return self.model.predict(X_3d, verbose=0)

    def save(self, path: str = None) -> str:
        """
        Save Keras model to disk.

        Args:
            path: Output directory path (default: models/cnn_model.keras)

        Returns:
            Path where model was saved
        """
        self._check_trained()
        if path is None:
            path = os.path.join(MODELS_DIR, "cnn_model.keras")
        self.model.save(path)
        logger.info("CNN model saved to %s", path)
        return path

    def load(self, path: str = None) -> "CNNModel":
        """
        Load a saved Keras model from disk.

        Args:
            path: Model file path (default: models/cnn_model.keras)

        Returns:
            self (for method chaining)
        """
        if path is None:
            path = os.path.join(MODELS_DIR, "cnn_model.keras")
        self.model = tf.keras.models.load_model(path)
        self.is_trained = True
        logger.info("CNN model loaded from %s", path)
        return self

    def _check_trained(self):
        """
        Guard against calling predict/save on an untrained or unbuilt CNN.

        Raises:
            RuntimeError: If build() or train() has not been called.
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model has not been trained. Call build() then train() first.")


# ── Autoencoder ────────────────────────────────────────────────────────────────

class AutoencoderModel:
    """
    Dense Autoencoder for unsupervised network anomaly detection.

    Trained exclusively on normal traffic to learn the manifold of benign
    network behavior. Anomalies are flagged when reconstruction error
    exceeds a threshold set at the 99th percentile of normal validation errors.

    Architecture:
        Encoder: Dense(input_dim) → Dense(64) → Dense(32) → Dense(16) [bottleneck]
        Decoder: Dense(32) → Dense(64) → Dense(input_dim)

    The bottleneck (encoding_dim=16) forces the network to compress normal
    traffic into a compact latent representation. Attack traffic, which lies
    outside the learned normal manifold, cannot be reconstructed accurately,
    producing a high MSE anomaly score.

    Anomaly Score: Mean Squared Error between input and reconstruction.
    Threshold: set at the Nth percentile of normal validation errors so that
    approximately (100-N)% of normal traffic is flagged as anomalous (FPR target).
    """

    def __init__(
        self,
        input_dim: int = 25,
        encoding_dim: int = 16,
        learning_rate: float = AE_LEARNING_RATE,
        epochs: int = AE_EPOCHS,
        batch_size: int = AE_BATCH_SIZE,
        threshold_percentile: int = 99,
    ):
        """
        Initialize Autoencoder model.

        Args:
            input_dim:             Number of input features
            encoding_dim:          Bottleneck dimension
            learning_rate:         Adam optimizer learning rate
            epochs:                Training epochs
            batch_size:            Mini-batch size
            threshold_percentile:  Percentile of normal errors for anomaly threshold
        """
        self.input_dim = input_dim
        self.encoding_dim = encoding_dim
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.threshold_percentile = threshold_percentile
        self.model = None
        self.threshold = None
        self.history = None
        self.is_trained = False
        logger.info(
            "AutoencoderModel initialized: input_dim=%d, bottleneck=%d, threshold_pct=%d",
            input_dim,
            encoding_dim,
            threshold_percentile,
        )

    def build(self) -> tf.keras.Model:
        """
        Construct and compile the Autoencoder architecture.

        Returns:
            Compiled Keras model
        """
        inputs = tf.keras.Input(shape=(self.input_dim,), name="ae_input")

        # Encoder
        x = tf.keras.layers.Dense(64, activation="relu", name="enc_1")(inputs)
        x = tf.keras.layers.Dense(32, activation="relu", name="enc_2")(x)
        encoded = tf.keras.layers.Dense(self.encoding_dim, activation="relu", name="bottleneck")(x)

        # Decoder
        x = tf.keras.layers.Dense(32, activation="relu", name="dec_1")(encoded)
        x = tf.keras.layers.Dense(64, activation="relu", name="dec_2")(x)
        decoded = tf.keras.layers.Dense(self.input_dim, activation="linear", name="reconstruction")(x)

        model = tf.keras.Model(inputs=inputs, outputs=decoded, name="Autoencoder_NIDS")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="mse",
        )
        model.summary(print_fn=logger.info)
        self.model = model
        return model

    def train(
        self,
        X_normal_train: np.ndarray,
        X_normal_val: np.ndarray = None,
    ) -> dict:
        """
        Train Autoencoder on normal traffic only.

        After training, sets the anomaly threshold at the specified percentile
        of reconstruction errors on the validation (or training) normal data.

        Args:
            X_normal_train: Normal-class training samples (n_samples, n_features)
            X_normal_val:   Normal-class validation samples for threshold setting

        Returns:
            Keras training history dictionary
        """
        if self.model is None:
            self.build()

        validation_data = None
        if X_normal_val is not None:
            validation_data = (X_normal_val, X_normal_val)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if validation_data else "loss",
                patience=7,
                restore_best_weights=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if validation_data else "loss",
                factor=0.5,
                patience=4,
                verbose=1,
            ),
        ]

        logger.info(
            "Training Autoencoder on %d normal samples for up to %d epochs...",
            len(X_normal_train),
            self.epochs,
        )
        history = self.model.fit(
            X_normal_train,
            X_normal_train,   # Target = input: the autoencoder learns to reconstruct
                              # its own input, so the loss is the reconstruction error.
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )
        self.history = history.history
        self.is_trained = True

        # Set anomaly threshold on validation data (or training data if no val)
        threshold_data = X_normal_val if X_normal_val is not None else X_normal_train
        self._set_threshold(threshold_data)

        return self.history

    def _set_threshold(self, X_normal: np.ndarray):
        """
        Compute and store the anomaly detection threshold.

        Threshold = Nth percentile of reconstruction errors on held-out normal
        validation data (not training data, to avoid overfitting the threshold).

        Setting at the 99th percentile means ~1% of normal traffic will be
        flagged as anomalous (theoretical FPR ≈ 1%). In practice, FPR may
        differ because the validation set is a sample of the true distribution.

        The threshold is saved alongside the model so that inference uses
        the same operating point as training without re-computation.

        Args:
            X_normal: Held-out normal traffic samples for threshold calibration
        """
        errors = self.reconstruction_error(X_normal)
        self.threshold = float(np.percentile(errors, self.threshold_percentile))
        logger.info(
            "Anomaly threshold set at %dth percentile: %.6f",
            self.threshold_percentile,
            self.threshold,
        )

    def reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """
        Compute per-sample mean squared reconstruction error.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Array of MSE values (n_samples,)
        """
        self._check_trained()
        X_reconstructed = self.model.predict(X, verbose=0)
        errors = np.mean(np.square(X - X_reconstructed), axis=1)
        return errors

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict binary anomaly labels (0=Normal, 1=Anomaly).

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Binary label array (0=Normal, 1=Anomaly)
        """
        self._check_trained()
        if self.threshold is None:
            raise RuntimeError("Threshold not set. Call train() or set_threshold() first.")
        errors = self.reconstruction_error(X)
        return (errors > self.threshold).astype(int)

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """
        Return raw reconstruction error scores (anomaly scores).

        Higher scores indicate more anomalous samples.

        Args:
            X: Feature matrix (n_samples, n_features)

        Returns:
            Anomaly score array (n_samples,)
        """
        return self.reconstruction_error(X)

    def set_threshold(self, threshold: float):
        """
        Manually override the anomaly threshold.

        Useful for threshold tuning experiments.

        Args:
            threshold: New threshold value
        """
        self.threshold = threshold
        logger.info("Anomaly threshold manually set to %.6f", threshold)

    def save(self, path: str = None) -> str:
        """
        Save Autoencoder model and threshold to disk.

        Args:
            path: Output model path (default: models/autoencoder.keras)

        Returns:
            Path where model was saved
        """
        self._check_trained()
        if path is None:
            path = os.path.join(MODELS_DIR, "autoencoder.keras")
        self.model.save(path)

        # Save threshold alongside model
        threshold_path = path.replace(".keras", "_threshold.npy")
        np.save(threshold_path, np.array([self.threshold]))
        logger.info("Autoencoder saved to %s (threshold: %.6f)", path, self.threshold)
        return path

    def load(self, path: str = None) -> "AutoencoderModel":
        """
        Load a saved Autoencoder model and threshold from disk.

        Args:
            path: Model file path (default: models/autoencoder.keras)

        Returns:
            self (for method chaining)
        """
        if path is None:
            path = os.path.join(MODELS_DIR, "autoencoder.keras")
        self.model = tf.keras.models.load_model(path)
        self.is_trained = True

        threshold_path = path.replace(".keras", "_threshold.npy")
        if os.path.exists(threshold_path):
            self.threshold = float(np.load(threshold_path)[0])
            logger.info("Autoencoder loaded from %s (threshold: %.6f)", path, self.threshold)
        else:
            logger.warning("Threshold file not found at %s. Set threshold manually.", threshold_path)

        return self

    def _check_trained(self):
        """
        Guard against calling predict/save on an untrained or unbuilt Autoencoder.

        Raises:
            RuntimeError: If build() or train() has not been called.
        """
        if not self.is_trained or self.model is None:
            raise RuntimeError("Model has not been trained. Call build() then train() first.")
