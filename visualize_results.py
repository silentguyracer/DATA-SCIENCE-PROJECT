"""
UCM_FibIoT2024 — Post-Training Visualizations
===============================================
Loads the trained model and generates publication-quality plots:
  1. Confusion matrix heatmap
  2. Feature importance bar chart
  3. Classification metrics comparison
  4. Normalized confusion matrix
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib
import time

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_UCM_FibIoT2024")
PLOT_DIR = os.path.join(BASE_DIR, "result_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

MODEL_PATH = os.path.join(BASE_DIR, "rf_model.joblib")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.joblib")
ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.joblib")

CSV_PATHS = {
    "HTTP_flood": os.path.join(DATASET_DIR, "HTTP flood", "HTTP_flood.csv"),
    "ICMP_flood": os.path.join(DATASET_DIR, "ICMP flood", "ICMP_flood.csv"),
    "SYN_flood":  os.path.join(DATASET_DIR, "SYN flood",  "SYN_flood.csv"),
}

SAMPLE_SIZE = 500_000
RANDOM_STATE = 42

# Plot style
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})

COLORS = {
    "HTTP_flood": "#FF6B6B",
    "ICMP_flood": "#4ECDC4",
    "SYN_flood":  "#45B7D1",
}


def save(fig, name):
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  ✓ Saved {name}")


def load_and_preprocess():
    """Mirror the preprocessing from set.py so we get matching features."""
    frames = []
    for label, path in CSV_PATHS.items():
        print(f"  Loading {label} ...", end=" ", flush=True)
        df = pd.read_csv(path, low_memory=False)
        total = len(df)
        if total > SAMPLE_SIZE:
            df = df.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
        df["Attack_Type"] = label
        frames.append(df)
        print(f"{len(df):,} rows")

    df = pd.concat(frames, ignore_index=True)

    # Clean
    if "No." in df.columns:
        df = df.drop(columns=["No."])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    for col in ["Source port", "Destination port"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["Length"] = pd.to_numeric(df["Length"], errors="coerce").fillna(0).astype(int)

    # Protocol encoding
    protocol_encoder = LabelEncoder()
    df["Protocol_encoded"] = protocol_encoder.fit_transform(df["Protocol"].astype(str))

    # IP flags
    df["Src_is_private"] = df["Source"].astype(str).str.match(
        r"^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)"
    ).astype(int)
    df["Dst_is_private"] = df["Destination"].astype(str).str.match(
        r"^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)"
    ).astype(int)
    df["Dst_is_multicast"] = df["Destination"].astype(str).str.match(
        r"^(224\.|239\.|ff[0-9a-f]{2}::)"
    ).astype(int)

    feature_cols = [
        "Length", "Source port", "Destination port",
        "Protocol_encoded", "Src_is_private", "Dst_is_private", "Dst_is_multicast",
    ]

    X = df[feature_cols].copy()
    y = df["Attack_Type"].copy()
    mask = X.notna().all(axis=1)
    X, y = X[mask], y[mask]

    return X, y


def main():
    print("=" * 60)
    print("  UCM_FibIoT2024 — Result Visualizations")
    print("=" * 60 + "\n")

    # ── Check for saved model ──
    if os.path.isfile(MODEL_PATH):
        print("Loading saved model artifacts...")
        rf_model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        label_encoder = joblib.load(ENCODER_PATH)
    else:
        print("❌ No saved model found. Run set.py first!")
        return

    # ── Load & preprocess data (same pipeline as set.py) ──
    print("\nLoading data for evaluation plots...")
    X, y = load_and_preprocess()

    y_encoded = label_encoder.transform(y)
    _, X_test, _, y_test = train_test_split(
        X, y_encoded, test_size=0.20, random_state=RANDOM_STATE, stratify=y_encoded
    )
    X_test_scaled = scaler.transform(X_test)
    y_pred = rf_model.predict(X_test_scaled)

    class_names = label_encoder.classes_

    # ────────────────────────────────
    # 1. CONFUSION MATRIX
    # ────────────────────────────────
    print("\n── 1. Confusion Matrix ──")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=2, linecolor="white", ax=ax,
        annot_kws={"size": 14, "fontweight": "bold"},
    )
    ax.set_title("Confusion Matrix", fontweight="bold", fontsize=16)
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    save(fig, "01_confusion_matrix.png")

    # ────────────────────────────────
    # 2. NORMALIZED CONFUSION MATRIX
    # ────────────────────────────────
    print("── 2. Normalized Confusion Matrix ──")
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Greens",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=2, linecolor="white", ax=ax,
        annot_kws={"size": 14, "fontweight": "bold"},
        vmin=0, vmax=1,
    )
    ax.set_title("Normalized Confusion Matrix", fontweight="bold", fontsize=16)
    ax.set_xlabel("Predicted Label", fontsize=13)
    ax.set_ylabel("True Label", fontsize=13)
    save(fig, "02_confusion_matrix_normalized.png")

    # ────────────────────────────────
    # 3. FEATURE IMPORTANCE
    # ────────────────────────────────
    print("── 3. Feature Importance ──")
    importances = rf_model.feature_importances_
    feat_names = X.columns
    sorted_idx = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        feat_names[sorted_idx], importances[sorted_idx],
        color=plt.cm.viridis(np.linspace(0.3, 0.9, len(sorted_idx))),
        edgecolor="white", linewidth=1.5,
    )
    ax.set_title("Feature Importances (Random Forest)", fontweight="bold", fontsize=16)
    ax.set_xlabel("Importance Score")
    for bar, val in zip(bars, importances[sorted_idx]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=10)
    save(fig, "03_feature_importance.png")

    # ────────────────────────────────
    # 4. PER-CLASS METRICS BAR CHART
    # ────────────────────────────────
    print("── 4. Per-Class Metrics ──")
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    metrics_df = pd.DataFrame(report).T
    metrics_df = metrics_df.loc[class_names, ["precision", "recall", "f1-score"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(class_names))
    width = 0.25
    ax.bar(x - width, metrics_df["precision"], width, label="Precision", color="#FF6B6B", edgecolor="white")
    ax.bar(x,         metrics_df["recall"],    width, label="Recall",    color="#4ECDC4", edgecolor="white")
    ax.bar(x + width, metrics_df["f1-score"],  width, label="F1-Score",  color="#45B7D1", edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1-Score per Attack Type", fontweight="bold", fontsize=16)
    ax.legend(fontsize=11, loc="lower right")

    # Add value labels
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=9, padding=2)
    save(fig, "04_per_class_metrics.png")

    # ────────────────────────────────
    # 5. ACCURACY SUMMARY
    # ────────────────────────────────
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Overall Accuracy: {acc*100:.2f}%")
    print(f"\n  Full Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))

    print(f"{'=' * 60}")
    print(f"  All result plots saved to: {PLOT_DIR}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
