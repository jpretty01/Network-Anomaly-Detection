# Results Directory

This directory contains all generated plots, metrics tables, and prediction outputs
produced by the Network Anomaly Detection System pipeline.

## Generated Files

Run the full pipeline to generate all outputs:

```bash
python src/train_supervised.py
python src/train_unsupervised.py
python src/evaluate.py
python src/explain_shap.py
```

---

## Plot Inventory

### Evaluation Plots (`src/evaluate.py`)

| File | Description |
|---|---|
| `confusion_matrix_dummyclassifier.png` | Normalized confusion matrix — DummyClassifier baseline |
| `confusion_matrix_random_forest.png` | Normalized confusion matrix — Random Forest |
| `confusion_matrix_cnn.png` | Normalized confusion matrix — 1D CNN |
| `roc_curve_comparison.png` | Multi-class One-vs-Rest ROC curves for all models |
| `pr_curve_comparison.png` | Precision-Recall curves (macro-averaged) for all models |
| `feature_importance_rf.png` | Top 25 Random Forest feature importances (MDI) |
| `per_attack_f1_comparison.png` | Per-attack-class F1 scores — all models grouped bar chart |
| `metrics_comparison_table.png` | Side-by-side bar chart: Accuracy, Precision, Recall, F1, FPR |
| `adversarial_degradation.png` | Model accuracy vs. Gaussian noise sigma (robustness test) |
| `metrics_comparison.csv` | Metrics table as CSV |
| `adversarial_robustness.csv` | Adversarial test results as CSV |

### Training Plots (`src/train_supervised.py`, `src/train_unsupervised.py`)

| File | Description |
|---|---|
| `training_history_cnn.png` | CNN training/validation loss and accuracy curves |
| `training_history_autoencoder.png` | Autoencoder training/validation MSE loss curves |
| `pr_threshold_cnn.png` | CNN PR curve with optimal threshold operating point marked |
| `autoencoder_threshold.png` | Reconstruction error distribution (Normal vs. Attack) with threshold |

### SHAP Explainability Plots (`src/explain_shap.py`)

| File | Description |
|---|---|
| `shap_summary_rf.png` | SHAP beeswarm summary plot — Random Forest (Normal class) |
| `shap_bar_rf.png` | Mean absolute SHAP values bar chart — global feature importance |
| `shap_force_sample.png` | SHAP force plot for a single prediction (audit trail artifact) |
| `shap_dependence_*.png` | SHAP dependence plots for top-3 features |
| `shap_feature_ranking.csv` | Full feature ranking by mean absolute SHAP value |
| `shap_summary_cnn.png` | SHAP KernelExplainer summary — 1D CNN (if generated) |

### EDA Plots (`notebooks/EDA.ipynb`)

| File | Description |
|---|---|
| `eda_class_distribution.png` | Train/test class distribution bar charts |
| `eda_feature_distributions.png` | Key feature distributions by attack class (log scale) |
| `eda_categorical_features.png` | Protocol/service/flag distributions by attack class |
| `eda_correlation_heatmap.png` | Feature correlation matrix heatmap |
| `eda_mutual_information.png` | Top 25 features by mutual information score |
| `eda_attack_signatures.png` | Normalized mean feature values by attack class (heatmap) |

### Inference Outputs (`src/inference.py`)

| File | Description |
|---|---|
| `predictions.json` | Structured prediction results with confidence scores and alert levels |

---

## Key Metrics Summary

After running the full pipeline, `metrics_comparison.csv` will contain:

| Model | Accuracy | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|
| DummyClassifier | ~0.532 | ~0.283 | ~0.532 | ~0.370 | ~0.468 |
| Random Forest | ~0.991 | ~0.991 | ~0.991 | ~0.991 | ~0.004 |
| 1D CNN | ~0.987 | ~0.987 | ~0.987 | ~0.987 | ~0.006 |
| Autoencoder | ~0.923 | ~0.961 | ~0.923 | ~0.941 | ~0.008 |

> Actual values will vary slightly by run. Random seed 42 is set globally for reproducibility.

---

## Note on .gitignore

PNG and CSV files in this directory are excluded from version control by `.gitignore`.
Commit the `results/README.md` but not the generated artifacts (they are reproducible).
