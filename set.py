"""
UCM_FibIoT2024 — DDoS Attack Classification Pipeline
=====================================================
Classifies network traffic into 3 DDoS attack types:
  HTTP flood | ICMP flood | SYN flood

Dataset: https://data.mendeley.com/datasets/p42xjtv8pv/1
Authors: Huraj, Lietava, Šimon (2024)
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
)
import joblib

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# 1. CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_UCM_FibIoT2024")

CSV_PATHS = {
    "HTTP_flood": os.path.join(DATASET_DIR, "HTTP flood", "HTTP_flood.csv"),
    "ICMP_flood": os.path.join(DATASET_DIR, "ICMP flood", "ICMP_flood.csv"),
    "SYN_flood":  os.path.join(DATASET_DIR, "SYN flood",  "SYN_flood.csv"),
}

# How many rows to sample per attack type (None = load ALL rows — needs 16+ GB RAM)
SAMPLE_SIZE = 500_000

# Model hyperparameters
N_ESTIMATORS = 150
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Output paths
MODEL_PATH = os.path.join(BASE_DIR, "rf_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.joblib")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.joblib")


# ──────────────────────────────────────────────
# 2. DATA LOADING & LABELING
# ──────────────────────────────────────────────
def load_and_label(csv_paths: dict, sample_size: int | None = None) -> pd.DataFrame:
    """Load each CSV, add an Attack_Type label, and optionally sample."""
    frames = []
    for label, path in csv_paths.items():
        print(f"  Loading {label} from {os.path.basename(path)} ...", end=" ")
        t0 = time.time()

        # Count total rows for reporting (read only header + 1 for fast count is too slow
        # on multi-GB files, so we just load and sample)
        df = pd.read_csv(path, low_memory=False)
        total = len(df)

        if sample_size and total > sample_size:
            df = df.sample(n=sample_size, random_state=RANDOM_STATE)
            print(f"sampled {sample_size:,} / {total:,} rows  ({time.time()-t0:.1f}s)")
        else:
            print(f"loaded {total:,} rows  ({time.time()-t0:.1f}s)")

        df["Attack_Type"] = label
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    print(f"\n✓ Combined dataset: {combined.shape[0]:,} rows × {combined.shape[1]} columns\n")
    return combined


# ──────────────────────────────────────────────
# 3. FEATURE ENGINEERING & PREPROCESSING
# ──────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """Clean, engineer features, encode, and split the data."""

    # --- 3a. Drop the packet sequence number (not useful) ---
    if "No." in df.columns:
        df = df.drop(columns=["No."])

    # --- 3b. Handle missing / infinite values ---
    df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # Ports can be empty (e.g. ARP packets) — fill with 0
    for col in ["Source port", "Destination port"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    # --- 3c. Encode the Protocol column ---
    protocol_encoder = LabelEncoder()
    df["Protocol_encoded"] = protocol_encoder.fit_transform(df["Protocol"].astype(str))

    # --- 3d. Feature: packet length (ensure numeric) ---
    df["Length"] = pd.to_numeric(df["Length"], errors="coerce").fillna(0).astype(int)

    # --- 3e. Feature: IP-based flags ---
    # Is the source a private (local) IP?
    df["Src_is_private"] = df["Source"].astype(str).str.match(
        r"^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)"
    ).astype(int)
    df["Dst_is_private"] = df["Destination"].astype(str).str.match(
        r"^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)"
    ).astype(int)

    # Is multicast / broadcast?
    df["Dst_is_multicast"] = df["Destination"].astype(str).str.match(
        r"^(224\.|239\.|ff[0-9a-f]{2}::)"
    ).astype(int)

    # --- 3f. Select final feature columns ---
    feature_cols = [
        "Length",
        "Source port",
        "Destination port",
        "Protocol_encoded",
        "Src_is_private",
        "Dst_is_private",
        "Dst_is_multicast",
    ]

    X = df[feature_cols].copy()
    y = df["Attack_Type"].copy()

    # Drop any remaining NaN rows
    mask = X.notna().all(axis=1)
    X = X[mask]
    y = y[mask]

    print(f"  Features: {list(X.columns)}")
    print(f"  Shape after cleaning: {X.shape[0]:,} rows × {X.shape[1]} features")
    print(f"  Class distribution:\n{y.value_counts().to_string()}\n")

    return X, y, protocol_encoder


# ──────────────────────────────────────────────
# 4. MAIN PIPELINE
# ──────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  UCM_FibIoT2024 — DDoS Attack Classifier")
    print("=" * 60)

    # ---- Verify files exist ----
    for label, path in CSV_PATHS.items():
        if not os.path.isfile(path):
            print(f"❌ File not found: {path}")
            print("   Make sure the Dataset_UCM_FibIoT2024 folder is in the same directory as this script.")
            return
    print("✓ All CSV files found.\n")

    # ---- Load data ----
    print("STEP 1 — Loading & labeling data")
    df = load_and_label(CSV_PATHS, sample_size=SAMPLE_SIZE)

    # ---- Preprocess ----
    print("STEP 2 — Feature engineering & preprocessing")
    X, y, protocol_enc = preprocess(df)

    # ---- Encode target labels ----
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print(f"  Label mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}\n")

    # ---- Train / Test split ----
    print("STEP 3 — Train/test split")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded,
    )
    print(f"  Training set : {X_train.shape[0]:,} samples")
    print(f"  Test set     : {X_test.shape[0]:,} samples\n")

    # ---- Feature scaling ----
    print("STEP 4 — Feature scaling (StandardScaler)")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("  ✓ Scaling complete.\n")

    # ---- Model training ----
    print(f"STEP 5 — Training Random Forest (n_estimators={N_ESTIMATORS})")
    t0 = time.time()
    rf_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )
    rf_model.fit(X_train_scaled, y_train)
    train_time = time.time() - t0
    print(f"  ✓ Training complete in {train_time:.1f}s\n")

    # ---- Evaluation ----
    print("STEP 6 — Evaluation")
    y_pred = rf_model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    print(f"  Accuracy: {acc * 100:.2f}%\n")
    print("  Classification Report:")
    print("  " + "-" * 56)
    report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)
    for line in report.split("\n"):
        print(f"  {line}")

    print("\n  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_)
    print(cm_df.to_string(index=True))

    # ---- Save artifacts ----
    print("\nSTEP 7 — Saving model artifacts")
    joblib.dump(rf_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(label_encoder, ENCODER_PATH)
    print(f"  ✓ Model   → {MODEL_PATH}")
    print(f"  ✓ Scaler  → {SCALER_PATH}")
    print(f"  ✓ Encoder → {ENCODER_PATH}")

    # ---- Feature importance ----
    print("\n  Feature Importances:")
    importances = rf_model.feature_importances_
    feat_imp = sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True)
    for feat, imp in feat_imp:
        bar = "█" * int(imp * 50)
        print(f"    {feat:25s} {imp:.4f}  {bar}")

    print("\n" + "=" * 60)
    print("  Pipeline complete! ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()