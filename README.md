# Dry Bean Classification

A supervised and unsupervised machine learning project on the [Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset), which describes seven dry bean varieties using physical and shape-derived measurements taken from bean images.

## Problem

Classify a dry bean sample into one of seven varieties (`BARBUNYA`, `BOMBAY`, `CALI`, `DERMASON`, `HOROZ`, `SEKER`, `SIRA`) using 16 numerical features describing its size and shape (e.g. area, perimeter, axis lengths, eccentricity, compactness, roundness).

- **Rows:** 13,611 samples (13,543 after removing duplicates)
- **Features:** 16 numerical, no categorical inputs
- **Target:** `Class` (7-way classification, moderately imbalanced)

## Contents

```
notebooks/Machine_Learning_Project (4).ipynb   # full analysis notebook
data/Dry_Bean_Dataset.xlsx                     # source dataset
```

## Methodology

The notebook is organized into 13 parts:

1. **Problem & Dataset Understanding** — framing the classification task and inspecting structure
2. **Initial Data Exploration** — shape, dtypes, summary statistics, class distribution
3. **Data Quality Assessment & Cleaning** — missing values, duplicate removal, invalid/negative values, outlier detection (boxplots + IQR)
4. **Exploratory Data Analysis** — feature distributions, correlation heatmap, per-class boxplots, area/perimeter relationship
5. **Feature Preparation** — all 16 features retained (no identifiers to drop, no categorical encoding needed)
6. **Data Splitting** — 80/20 stratified train/test split, 5-fold stratified cross-validation, `StandardScaler` fit on training data only (applied for KNN/SVM, skipped for tree-based models)
7. **Model Development** — Random Forest, KNN, SVM (RBF kernel), Gradient Boosting
8. **Model Evaluation** — accuracy, precision, recall, F1, confusion matrices on the held-out test set
9. **Overfitting/Underfitting Analysis** — training vs. validation accuracy gap per model
10. **Hyperparameter Experiments** — grid sweeps over `max_depth` (RF), `n_neighbors` (KNN), `C` (SVM), `learning_rate` (GB)
11. **Model Comparison & Selection** — final model choice with justification
12. **Error Analysis** — misclassification patterns between specific class pairs
13. **Unsupervised Learning** — K-Means and Hierarchical (Ward) clustering with PCA visualization and cluster profiling

## Results

### Test set performance

| Model | Test Accuracy | Test F1 (weighted) |
|---|---|---|
| Random Forest | 91.99% | 91.98% |
| KNN | 91.55% | 91.57% |
| **SVM (RBF)** | **92.10%** | **92.11%** |
| Gradient Boosting | 91.77% | 91.77% |

### Overfitting gap (train − validation accuracy)

| Model | Train Acc. | Val. Acc. | Gap |
|---|---|---|---|
| Random Forest | 100.00% | 92.29% | 7.71% |
| Gradient Boosting | 96.44% | 92.85% | 3.59% |
| KNN | 94.24% | 92.09% | 2.15% |
| SVM | 93.42% | 93.00% | 0.42% |

**Selected model: SVM (RBF kernel, C=10 after tuning).** It had the best cross-validated accuracy (93.27%), the highest test F1 score, and by far the smallest train/validation gap — the strongest evidence of generalizing rather than memorizing.

### Error analysis

The dominant confusion is between **DERMASON** and **SIRA** (49 and 47 samples misclassified into each other), with a secondary confusion between **BARBUNYA** and **CALI**. **BOMBAY** is very well separated from the other classes, consistent with it being the largest bean variety by a wide margin.

### Clustering

Silhouette scores selected **K = 3** as the natural number of clusters in the (unlabeled) feature space:

| Method | Silhouette Score |
|---|---|
| K-Means | 0.4044 |
| Hierarchical (Ward) | 0.4030 |

Both methods converge on the same three profiles: **small & round**, **medium & elongated**, and **large** beans — a coarser grouping than the 7 true varieties, since several varieties share similar size/shape ranges.

## Tech stack

`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn` (preprocessing, model selection, ensemble/SVM/KNN classifiers, clustering, PCA, metrics)

## Running it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl
jupyter notebook "notebooks/Machine_Learning_Project (4).ipynb"
```
