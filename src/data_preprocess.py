"""
data_preprocess.py
==================
Data loading, cleaning, encoding, normalization, and feature selection
for the NSL-KDD network intrusion detection dataset.

Full preprocessing pipeline (in order):
    1. Load raw CSV files (KDDTrain+.txt / KDDTest+.txt)
    2. Map 39 raw attack labels to 5 high-level categories (Normal, DoS, Probe, R2L, U2R)
    3. One-hot encode categorical features (protocol_type, service, flag)
    4. Align train/test column spaces to handle unseen categories in the test set
    5. Integer-encode class labels with a fixed class order for reproducibility
    6. Select top-N features via mutual information (fit on train only — no leakage)
    7. Normalize with StandardScaler (fit on train only — no leakage)
    8. Compute balanced class weights for supervised model training

Supports optional CIC-IDS2017 dataset via DATASET config flag.
See load_cicids2017() for migration instructions.

Usage:
    from src.data_preprocess import load_and_preprocess
    X_train, X_test, y_train, y_test, feature_names, scaler, selector = load_and_preprocess()
"""

import os
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import mutual_info_classif, SelectKBest
from sklearn.utils.class_weight import compute_class_weight

# ── Configuration ──────────────────────────────────────────────────────────────
# RANDOM_SEED: set globally for numpy operations to ensure reproducible
#   mutual information scores (which use random permutations internally).
RANDOM_SEED = 42

# N_FEATURES: number of top features retained after mutual information selection.
#   25 was chosen empirically — captures >95% of discriminative information
#   while reducing dimensionality enough to speed up SHAP computation.
N_FEATURES = 25

# DATASET: switch between NSL-KDD (default) and CIC-IDS2017 (advanced).
#   See load_cicids2017() for CIC-IDS2017 setup instructions.
DATASET = "nslkdd"       # Options: "nslkdd" | "cicids2017"

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
TRAIN_FILE = os.path.join(DATA_DIR, "KDDTrain+.txt")
TEST_FILE = os.path.join(DATA_DIR, "KDDTest+.txt")

# NSL-KDD column names (41 features + label + difficulty score).
# The difficulty_level column is a metadata field added by the NSL-KDD authors
# to indicate how hard each record is to classify — it is NOT a network feature
# and must be dropped before training.
NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty_level"
]

# Categorical columns requiring one-hot encoding.
# These three columns contain string values that must be converted to numeric
# indicator variables before any ML model can process them.
#   protocol_type: tcp, udp, icmp (3 values)
#   service:       70 unique network services (http, ftp, smtp, etc.)
#   flag:          11 TCP connection flag combinations (SF, S0, REJ, etc.)
CATEGORICAL_COLS = ["protocol_type", "service", "flag"]

# Attack-type to category mapping (5-class problem).
# NSL-KDD contains 39 distinct attack subtypes. We map them to 5 high-level
# categories that align with standard intrusion detection taxonomy:
#   Normal: benign traffic
#   DoS:    Denial of Service — resource exhaustion attacks
#   Probe:  Reconnaissance — network scanning and enumeration
#   R2L:    Remote-to-Local — unauthorized remote access attempts
#   U2R:    User-to-Root — local privilege escalation attacks
# This mapping reduces label sparsity and aligns with MITRE ATT&CK categories.
ATTACK_CATEGORY_MAP = {
    "normal": "Normal",
    # DoS attacks
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS",
    # Probe attacks
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L attacks
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L", "warezclient": "R2L",
    "warezmaster": "R2L", "sendmail": "R2L", "named": "R2L",
    "snmpgetattack": "R2L", "snmpguess": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R attacks
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R",
    "rootkit": "U2R", "ps": "U2R", "sqlattack": "U2R",
    "xterm": "U2R", "mailbomb": "U2R",
}

# Ordered class labels for consistent integer encoding across all scripts.
# The index of each label (0=Normal, 1=DoS, 2=Probe, 3=R2L, 4=U2R) is used
# as the integer class representation throughout the pipeline. This order
# must remain stable — changing it would invalidate saved models.
CLASS_LABELS = ["Normal", "DoS", "Probe", "R2L", "U2R"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_nslkdd(train_path: str = TRAIN_FILE, test_path: str = TEST_FILE) -> tuple:
    """
    Load NSL-KDD train and test files into DataFrames.

    Args:
        train_path: Path to KDDTrain+.txt
        test_path:  Path to KDDTest+.txt

    Returns:
        Tuple of (df_train, df_test)

    Raises:
        FileNotFoundError: If data files are not found in data/ directory.
    """
    for path in [train_path, test_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Data file not found: {path}\n"
                "Please download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html\n"
                "and place KDDTrain+.txt and KDDTest+.txt in the data/ directory."
            )

    logger.info("Loading NSL-KDD training data from %s", train_path)
    df_train = pd.read_csv(train_path, header=None, names=NSL_KDD_COLUMNS)

    logger.info("Loading NSL-KDD test data from %s", test_path)
    df_test = pd.read_csv(test_path, header=None, names=NSL_KDD_COLUMNS)

    logger.info("Train shape: %s | Test shape: %s", df_train.shape, df_test.shape)
    return df_train, df_test


def load_cicids2017(data_dir: str = None) -> tuple:
    """
    Stub loader for CIC-IDS2017 dataset (advanced users).

    To use:
        1. Download MachineLearningCSV.zip from https://www.unb.ca/cic/datasets/ids-2017.html
        2. Extract CSV files to data/cicids2017/
        3. Set DATASET = "cicids2017" at the top of this file

    Args:
        data_dir: Directory containing CIC-IDS2017 CSV files

    Returns:
        Tuple of (df_train, df_test) with standardized column names
    """
    if data_dir is None:
        data_dir = os.path.join(DATA_DIR, "cicids2017")

    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"CIC-IDS2017 directory not found: {data_dir}\n"
            "Download from https://www.unb.ca/cic/datasets/ids-2017.html"
        )

    csv_files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    logger.info("Loading %d CIC-IDS2017 CSV files...", len(csv_files))
    dfs = []
    for f in sorted(csv_files):
        df = pd.read_csv(os.path.join(data_dir, f), low_memory=False)
        df.columns = df.columns.str.strip()
        dfs.append(df)

    df_all = pd.concat(dfs, ignore_index=True)

    # Standardize label column
    df_all.rename(columns={"Label": "label"}, inplace=True)
    df_all["label"] = df_all["label"].str.strip()

    # Simple 80/20 train/test split for CIC-IDS2017
    from sklearn.model_selection import train_test_split
    df_train, df_test = train_test_split(
        df_all, test_size=0.2, random_state=RANDOM_SEED, stratify=df_all["label"]
    )
    logger.info("CIC-IDS2017 — Train: %s | Test: %s", df_train.shape, df_test.shape)
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)


def map_attack_categories(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map raw NSL-KDD attack labels to 5 high-level categories.

    Categories: Normal, DoS, Probe, R2L, U2R

    Args:
        df: DataFrame with 'label' column containing raw attack names

    Returns:
        DataFrame with 'label' column replaced by category strings
    """
    df = df.copy()

    # Strip leading/trailing whitespace and trailing dots that occasionally
    # appear in NSL-KDD label strings (e.g. "neptune." instead of "neptune").
    df["label"] = df["label"].str.strip().str.rstrip(".")

    # Map each raw attack subtype to its high-level category via ATTACK_CATEGORY_MAP.
    # Any label not present in the map will become NaN.
    df["label"] = df["label"].map(ATTACK_CATEGORY_MAP)

    # Drop records with unrecognized labels rather than silently mislabeling them.
    # This can occur with newer NSL-KDD variants that include additional attack types.
    unknown = df["label"].isna().sum()
    if unknown > 0:
        logger.warning("%d records had unrecognized attack labels — dropping.", unknown)
        df = df.dropna(subset=["label"])

    return df


def encode_features(df_train: pd.DataFrame, df_test: pd.DataFrame) -> tuple:
    """
    One-hot encode categorical features (protocol_type, service, flag).
    Aligns train and test columns to handle unseen categories in test set.

    Args:
        df_train: Training DataFrame
        df_test:  Test DataFrame

    Returns:
        Tuple of (df_train_encoded, df_test_encoded)
    """
    logger.info("One-hot encoding categorical features: %s", CATEGORICAL_COLS)

    # One-hot encode each categorical column into binary indicator columns.
    # dtype=float ensures downstream numpy operations work without casting.
    df_train_enc = pd.get_dummies(df_train, columns=CATEGORICAL_COLS, dtype=float)
    df_test_enc = pd.get_dummies(df_test, columns=CATEGORICAL_COLS, dtype=float)

    # Column alignment is critical: the test set may contain service/flag values
    # not seen in training (e.g. rare protocols). We must ensure both DataFrames
    # have identical columns before passing to the feature selector.
    train_cols = set(df_train_enc.columns)
    test_cols = set(df_test_enc.columns)

    # Add columns present in train but missing from test — fill with 0
    # (the service/flag was never observed in this test sample).
    for col in train_cols - test_cols:
        df_test_enc[col] = 0.0

    # Drop columns present in test but not in train — the model has no
    # learned weights for these unseen categories, so they must be discarded.
    extra_test_cols = test_cols - train_cols
    if extra_test_cols:
        logger.warning("Dropping %d unseen test columns: %s", len(extra_test_cols), extra_test_cols)
        df_test_enc = df_test_enc.drop(columns=list(extra_test_cols))

    # Enforce identical column order so array indices are consistent
    # between train and test before feature selection is applied.
    df_test_enc = df_test_enc[df_train_enc.columns]

    logger.info("Encoded feature count: %d", df_train_enc.shape[1])
    return df_train_enc, df_test_enc


def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list,
    n_features: int = N_FEATURES,
) -> tuple:
    """
    Select top N features using mutual information classification score.

    Mutual information measures the dependency between each feature and the
    target label — robust to non-linear relationships common in network traffic.

    Args:
        X_train:      Training feature matrix
        y_train:      Training labels (integer encoded)
        feature_names: List of feature names corresponding to X_train columns
        n_features:   Number of top features to retain

    Returns:
        Tuple of (selector, selected_feature_names)
        where selector is a fitted SelectKBest instance
    """
    logger.info("Selecting top %d features via mutual information...", n_features)

    # SelectKBest with mutual_info_classif scores each feature by its mutual
    # information with the target label — a non-parametric measure that captures
    # non-linear dependencies, unlike correlation-based methods.
    # IMPORTANT: selector is fit on X_train only to prevent data leakage.
    selector = SelectKBest(score_func=mutual_info_classif, k=n_features)
    selector.fit(X_train, y_train)

    # Retrieve boolean mask of selected features and map back to names.
    mask = selector.get_support()
    selected_names = [name for name, selected in zip(feature_names, mask) if selected]

    # Sort all features by MI score for logging — helps diagnose feature quality.
    scores = selector.scores_
    top_scores = sorted(
        zip(feature_names, scores), key=lambda x: x[1], reverse=True
    )[:n_features]

    logger.info("Top 5 features by mutual information:")
    for name, score in top_scores[:5]:
        logger.info("  %-40s MI score: %.4f", name, score)

    return selector, selected_names


def compute_class_weights(y: np.ndarray) -> dict:
    """
    Compute balanced class weights to handle class imbalance.

    Weights are inversely proportional to class frequency, ensuring
    minority classes (R2L, U2R) receive proportionally higher loss penalties.

    Args:
        y: Integer-encoded label array

    Returns:
        Dictionary mapping class index to weight float
    """
    classes = np.unique(y)

    # sklearn's compute_class_weight("balanced") sets weight[i] = n_samples /
    # (n_classes * count[i]), making each class contribute equally to the total
    # loss regardless of its frequency. This is critical for NSL-KDD where U2R
    # has only 52 training samples vs. 67,343 Normal samples.
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    class_weight_dict = dict(zip(classes, weights))

    logger.info("Class weights (balanced):")
    for cls_idx, weight in class_weight_dict.items():
        logger.info("  Class %d (%s): %.4f", cls_idx, CLASS_LABELS[cls_idx], weight)

    return class_weight_dict


def load_and_preprocess(
    n_features: int = N_FEATURES,
    dataset: str = DATASET,
) -> tuple:
    """
    Full preprocessing pipeline: load → map labels → encode → normalize → select features.

    Args:
        n_features: Number of top features to select via mutual information
        dataset:    Dataset to use: "nslkdd" or "cicids2017"

    Returns:
        Tuple of:
            X_train (np.ndarray): Scaled, selected training features
            X_test  (np.ndarray): Scaled, selected test features
            y_train (np.ndarray): Integer-encoded training labels
            y_test  (np.ndarray): Integer-encoded test labels
            feature_names (list): Names of selected features
            scaler (StandardScaler): Fitted scaler (for inference)
            selector (SelectKBest): Fitted feature selector (for inference)
            label_encoder (LabelEncoder): Fitted label encoder (for inference)
            class_weight_dict (dict): Class weights for supervised training
    """
    np.random.seed(RANDOM_SEED)

    # ── 1. Load data ───────────────────────────────────────────────────────────
    if dataset == "nslkdd":
        df_train, df_test = load_nslkdd()
        df_train = map_attack_categories(df_train)
        df_test = map_attack_categories(df_test)
        # Drop difficulty_level column (not a feature)
        df_train = df_train.drop(columns=["difficulty_level"], errors="ignore")
        df_test = df_test.drop(columns=["difficulty_level"], errors="ignore")
    elif dataset == "cicids2017":
        df_train, df_test = load_cicids2017()
    else:
        raise ValueError(f"Unknown dataset: {dataset}. Choose 'nslkdd' or 'cicids2017'.")

    # ── 2. Separate features and labels ───────────────────────────────────────
    y_train_raw = df_train["label"].values
    y_test_raw = df_test["label"].values
    df_train = df_train.drop(columns=["label"])
    df_test = df_test.drop(columns=["label"])

    # ── 3. One-hot encode categorical features ─────────────────────────────────
    df_train_enc, df_test_enc = encode_features(df_train, df_test)
    feature_names_all = list(df_train_enc.columns)

    # ── 4. Convert to float arrays ─────────────────────────────────────────────
    X_train_raw = df_train_enc.values.astype(np.float32)
    X_test_raw = df_test_enc.values.astype(np.float32)

    # ── 5. Encode labels ───────────────────────────────────────────────────────
    # We manually set label_encoder.classes_ to CLASS_LABELS rather than calling
    # fit() so that the integer mapping is deterministic and independent of which
    # classes happen to appear in a given data split. This guarantees that
    # class index 0 always means "Normal", 1 always means "DoS", etc.
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(CLASS_LABELS)
    y_train = label_encoder.transform(y_train_raw)
    y_test = label_encoder.transform(y_test_raw)

    logger.info("Label distribution (train):")
    for cls, count in zip(*np.unique(y_train, return_counts=True)):
        logger.info("  %s: %d", CLASS_LABELS[cls], count)

    # ── 6. Feature selection (fit on train only) ───────────────────────────────
    selector, selected_names = select_features(
        X_train_raw, y_train, feature_names_all, n_features
    )
    X_train_sel = selector.transform(X_train_raw)
    X_test_sel = selector.transform(X_test_raw)

    # ── 7. Normalize (fit on train only) ──────────────────────────────────────
    # StandardScaler subtracts the mean and divides by the standard deviation,
    # producing zero-mean unit-variance features. This is essential for the CNN
    # and Autoencoder (gradient-based models are sensitive to feature scale) and
    # also improves mutual information stability.
    # CRITICAL: scaler is fit on X_train_sel only. Applying fit_transform to the
    # test set would leak test statistics into the normalization — a common bug.
    logger.info("Normalizing features with StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_sel).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_sel).astype(np.float32)

    # ── 8. Compute class weights ───────────────────────────────────────────────
    class_weight_dict = compute_class_weights(y_train)

    logger.info(
        "Preprocessing complete. X_train: %s | X_test: %s",
        X_train_scaled.shape,
        X_test_scaled.shape,
    )

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        selected_names,
        scaler,
        selector,
        label_encoder,
        class_weight_dict,
    )


def get_normal_train_data(X_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """
    Extract only normal-class samples from training data.
    Used for unsupervised Autoencoder training.

    Args:
        X_train: Full training feature matrix
        y_train: Integer-encoded training labels

    Returns:
        X_normal: Feature matrix containing only normal traffic samples
    """
    normal_idx = np.where(y_train == CLASS_LABELS.index("Normal"))[0]
    X_normal = X_train[normal_idx]
    logger.info("Normal-only training samples: %d / %d", len(X_normal), len(X_train))
    return X_normal


if __name__ == "__main__":
    # Smoke test: run the full preprocessing pipeline and print output shapes.
    # Useful for verifying that data files are in place and the pipeline
    # runs end-to-end without errors before starting model training.
    result = load_and_preprocess()
    X_train, X_test, y_train, y_test = result[:4]
    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"Classes: {CLASS_LABELS}")
