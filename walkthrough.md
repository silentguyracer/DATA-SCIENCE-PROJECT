# UCM_FibIoT2024 — DDoS Classification Pipeline Walkthrough

## What Was Built

A complete machine learning pipeline to classify DDoS attacks from the UCM_FibIoT2024 dataset into 3 types: **HTTP flood**, **ICMP flood**, and **SYN flood**.

---

## Dataset Summary

| Attack Type | CSV Size | Total Rows | Avg Packet Length | Unique Protocols |
|-------------|----------|------------|-------------------|------------------|
| HTTP flood  | 963 MB   | 10,799,707 | 255.6 bytes       | 22               |
| ICMP flood  | 956 MB   | 11,203,031 | 60.7 bytes        | 19               |
| SYN flood   | 2.13 GB  | 22,780,665 | 67.5 bytes        | 98               |
| **Total**   | **4.0 GB** | **44,783,403** | — | — |

---

## Files Created / Modified

### 1. [set.py](file:///d:/Coding/Dataset%20Data%20Science/set.py) — Main ML Pipeline (REWRITTEN)

**Fixes applied:**
- ✅ Corrected file paths to subdirectories
- ✅ Added `Attack_Type` labels derived from file source
- ✅ Smart sampling (500K rows/type) to handle 4 GB dataset
- ✅ 7 engineered features (Length, ports, protocol, IP flags)
- ✅ Proper train/test split (80/20, stratified)
- ✅ StandardScaler for feature normalization
- ✅ Random Forest with 150 estimators + balanced class weights
- ✅ Model + scaler + encoder saved as `.joblib` files

### 2. [eda.py](file:///d:/Coding/Dataset%20Data%20Science/eda.py) — Exploratory Data Analysis (NEW)

Generates 7 visualization plots saved to `eda_plots/`.

### 3. [visualize_results.py](file:///d:/Coding/Dataset%20Data%20Science/visualize_results.py) — Result Visualizations (NEW)

Loads the trained model and generates 4 publication-quality plots saved to `result_plots/`.

---

## Model Results

| Metric | HTTP flood | ICMP flood | SYN flood |
|--------|-----------|-----------|----------|
| Precision | 1.00 | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 | 1.00 |
| F1-Score | 1.00 | 1.00 | 1.00 |

> **Overall Accuracy: 99.81%**

### Confusion Matrix

|  | Predicted HTTP | Predicted ICMP | Predicted SYN |
|--|---------------|----------------|--------------|
| **HTTP** | 99,807 | 78 | 115 |
| **ICMP** | 103 | 99,858 | 39 |
| **SYN** | 180 | 46 | 99,774 |

### Feature Importances (Top → Bottom)

| Feature | Importance |
|---------|-----------|
| Src_is_private | 0.2746 |
| Destination port | 0.2593 |
| Source port | 0.2131 |
| Protocol_encoded | 0.1431 |
| Length | 0.0823 |
| Dst_is_private | 0.0274 |
| Dst_is_multicast | 0.0001 |

---

## Generated Visualizations

### EDA Plots (`eda_plots/`)

````carousel
![Class Distribution](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/01_class_distribution.png)
<!-- slide -->
![Protocol Distribution](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/02_protocol_distribution.png)
<!-- slide -->
![Packet Length Distribution](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/03_packet_length_distribution.png)
<!-- slide -->
![Packet Length Boxplot](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/04_packet_length_boxplot.png)
<!-- slide -->
![Destination Ports](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/05_destination_ports.png)
<!-- slide -->
![Top Source IPs](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/06_top_source_ips.png)
<!-- slide -->
![Correlation Heatmap](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/07_correlation_heatmap.png)
````

### Result Plots (`result_plots/`)

````carousel
![Confusion Matrix](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/01_confusion_matrix.png)
<!-- slide -->
![Normalized Confusion Matrix](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/02_confusion_matrix_normalized.png)
<!-- slide -->
![Feature Importance](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/03_feature_importance.png)
<!-- slide -->
![Per-Class Metrics](C:/Users/SAHIL/.gemini/antigravity/brain/fae56d5e-b571-426b-8476-27a9576d7e81/04_per_class_metrics.png)
````

---

## Saved Artifacts

| File | Purpose |
|------|---------|
| `rf_model.joblib` | Trained Random Forest model |
| `scaler.joblib` | StandardScaler (fitted on training data) |
| `label_encoder.joblib` | LabelEncoder (attack type → integer mapping) |
