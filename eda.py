"""
UCM_FibIoT2024 — Exploratory Data Analysis (EDA)
=================================================
Generates statistics and visualizations for the DDoS dataset.
Saves all plots to an 'eda_plots/' directory.
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset_UCM_FibIoT2024")
PLOT_DIR = os.path.join(BASE_DIR, "eda_plots")
os.makedirs(PLOT_DIR, exist_ok=True)

CSV_PATHS = {
    "HTTP_flood": os.path.join(DATASET_DIR, "HTTP flood", "HTTP_flood.csv"),
    "ICMP_flood": os.path.join(DATASET_DIR, "ICMP flood", "ICMP_flood.csv"),
    "SYN_flood":  os.path.join(DATASET_DIR, "SYN flood",  "SYN_flood.csv"),
}

# Sample size per file for EDA (keeps things fast)
SAMPLE_SIZE = 300_000

# Plot style
sns.set_theme(style="darkgrid", palette="viridis")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


def load_sampled(csv_paths: dict, sample_size: int) -> pd.DataFrame:
    """Load and sample each CSV, attaching an Attack_Type label."""
    frames = []
    for label, path in csv_paths.items():
        print(f"  Loading {label} ...", end=" ", flush=True)
        t0 = time.time()
        df = pd.read_csv(path, low_memory=False)
        total = len(df)
        if total > sample_size:
            df = df.sample(n=sample_size, random_state=42)
        df["Attack_Type"] = label
        frames.append(df)
        print(f"{len(df):,} / {total:,} rows ({time.time()-t0:.1f}s)")
    return pd.concat(frames, ignore_index=True)


def save(fig, name):
    """Save a figure and close it."""
    path = os.path.join(PLOT_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"    ✓ Saved {name}")


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  UCM_FibIoT2024 — Exploratory Data Analysis")
    print("=" * 60 + "\n")

    # ── Load ──
    print("Loading data (sampled)...")
    df = load_sampled(CSV_PATHS, SAMPLE_SIZE)
    print(f"\nCombined: {df.shape[0]:,} rows × {df.shape[1]} columns\n")

    # Clean numerics
    for col in ["Length", "Source port", "Destination port"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # ────────────────────────────────
    # 1. BASIC STATISTICS
    # ────────────────────────────────
    print("── 1. Basic Statistics ──")
    print(f"Columns: {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes}\n")
    print(f"Missing values:\n{df.isnull().sum()}\n")

    for attack in df["Attack_Type"].unique():
        subset = df[df["Attack_Type"] == attack]
        print(f"  {attack:12s} — {len(subset):>8,} rows | "
              f"Avg Length: {subset['Length'].mean():>8.1f} | "
              f"Protocols: {subset['Protocol'].nunique()}")
    print()

    # ────────────────────────────────
    # 2. CLASS BALANCE
    # ────────────────────────────────
    print("── 2. Class Distribution ──")
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = df["Attack_Type"].value_counts()
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1000,
                f"{val:,}", ha="center", va="bottom", fontweight="bold", fontsize=11)
    ax.set_title("Samples per Attack Type", fontweight="bold")
    ax.set_ylabel("Number of Packets")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x/1e3:.0f}K"))
    save(fig, "01_class_distribution.png")

    # ────────────────────────────────
    # 3. PROTOCOL DISTRIBUTION
    # ────────────────────────────────
    print("── 3. Protocol Distribution ──")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (attack, color) in zip(axes, zip(df["Attack_Type"].unique(), colors)):
        subset = df[df["Attack_Type"] == attack]
        top_proto = subset["Protocol"].value_counts().head(10)
        ax.barh(top_proto.index[::-1], top_proto.values[::-1], color=color, edgecolor="white")
        ax.set_title(attack, fontweight="bold")
        ax.set_xlabel("Count")
    fig.suptitle("Top 10 Protocols per Attack Type", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "02_protocol_distribution.png")

    # ────────────────────────────────
    # 4. PACKET LENGTH DISTRIBUTION
    # ────────────────────────────────
    print("── 4. Packet Length Distribution ──")
    fig, ax = plt.subplots(figsize=(12, 6))
    for attack, color in zip(df["Attack_Type"].unique(), colors):
        subset = df[df["Attack_Type"] == attack]["Length"].dropna()
        ax.hist(subset, bins=100, alpha=0.6, label=attack, color=color, edgecolor="none")
    ax.set_title("Packet Length Distribution by Attack Type", fontweight="bold")
    ax.set_xlabel("Packet Length (bytes)")
    ax.set_ylabel("Frequency")
    ax.legend(fontsize=11)
    ax.set_xlim(0, df["Length"].quantile(0.99))  # trim outliers
    save(fig, "03_packet_length_distribution.png")

    # ────────────────────────────────
    # 5. PACKET LENGTH BOX PLOT
    # ────────────────────────────────
    print("── 5. Packet Length Box Plot ──")
    fig, ax = plt.subplots(figsize=(10, 6))
    df_box = df[["Attack_Type", "Length"]].dropna()
    # Clip for visibility
    df_box["Length"] = df_box["Length"].clip(upper=df_box["Length"].quantile(0.99))
    sns.boxplot(data=df_box, x="Attack_Type", y="Length", palette=colors, ax=ax,
                fliersize=1, linewidth=1.5)
    ax.set_title("Packet Length by Attack Type", fontweight="bold")
    ax.set_ylabel("Length (bytes)")
    save(fig, "04_packet_length_boxplot.png")

    # ────────────────────────────────
    # 6. DESTINATION PORT ANALYSIS
    # ────────────────────────────────
    print("── 6. Destination Port Analysis ──")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (attack, color) in zip(axes, zip(df["Attack_Type"].unique(), colors)):
        subset = df[df["Attack_Type"] == attack]["Destination port"].dropna()
        subset = subset[subset > 0]
        top_ports = subset.value_counts().head(10)
        ax.barh([str(int(p)) for p in top_ports.index[::-1]], top_ports.values[::-1],
                color=color, edgecolor="white")
        ax.set_title(attack, fontweight="bold")
        ax.set_xlabel("Count")
    fig.suptitle("Top 10 Destination Ports per Attack Type", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "05_destination_ports.png")

    # ────────────────────────────────
    # 7. SOURCE IP FREQUENCY
    # ────────────────────────────────
    print("── 7. Top Source IPs ──")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (attack, color) in zip(axes, zip(df["Attack_Type"].unique(), colors)):
        subset = df[df["Attack_Type"] == attack]
        top_src = subset["Source"].value_counts().head(10)
        labels = [str(s)[:18] for s in top_src.index[::-1]]
        ax.barh(labels, top_src.values[::-1], color=color, edgecolor="white")
        ax.set_title(attack, fontweight="bold")
        ax.set_xlabel("Packets sent")
    fig.suptitle("Top 10 Source Addresses per Attack Type", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    save(fig, "06_top_source_ips.png")

    # ────────────────────────────────
    # 8. CORRELATION HEATMAP
    # ────────────────────────────────
    print("── 8. Correlation Heatmap ──")
    num_cols = ["Length", "Source port", "Destination port"]
    corr = df[num_cols].dropna().corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, linewidths=1,
                fmt=".3f", ax=ax, square=True)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold")
    save(fig, "07_correlation_heatmap.png")

    # ────────────────────────────────
    # 9. SUMMARY TABLE
    # ────────────────────────────────
    print("\n── Summary Statistics per Attack Type ──\n")
    summary = df.groupby("Attack_Type").agg(
        total_packets=("Length", "count"),
        avg_length=("Length", "mean"),
        std_length=("Length", "std"),
        min_length=("Length", "min"),
        max_length=("Length", "max"),
        unique_protocols=("Protocol", "nunique"),
        unique_sources=("Source", "nunique"),
        unique_destinations=("Destination", "nunique"),
    ).round(2)
    print(summary.to_string())

    print(f"\n{'=' * 60}")
    print(f"  All plots saved to: {PLOT_DIR}")
    print(f"  Total plots: 7")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
