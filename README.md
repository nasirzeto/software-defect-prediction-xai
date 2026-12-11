# Software Defect Prediction with Explainable ML

A reproducible benchmark comparing **classical** vs. **ensemble** machine-learning models for software defect prediction, with **SHAP/LIME explainability** analysis on the PROMISE / NASA MDP datasets.

> Why this matters: defect-prediction models are often judged on accuracy alone. But a model that is accurate yet opaque is hard to trust. This project pairs a rigorous performance comparison with interpretability analysis to answer not just *"which model predicts best"* but *"what does the model actually learn?"*

## Datasets

PROMISE / NASA MDP (Metrics Data Program) benchmarks — static code metrics with a binary "defective" label.

| Dataset | Samples | Features | Defective rate |
|---|---|---|---|
| CM1 | 505 | 37 | 9.5% |
| JM1 | 10,878 | 21 | 19.3% |
| KC1 | 2,107 | 21 | 15.4% |
| PC1 | 1,107 | 37 | 6.9% |

## Models

- **Classical:** Logistic Regression, SVM (RBF), k-Nearest Neighbors, Decision Tree
- **Ensemble:** Random Forest, Gradient Boosting

## Method

- Stratified **10-fold cross-validation** (not a single split)
- Class imbalance handled with **SMOTE** inside each fold (no leakage)
- Field-standard metrics: **AUC-ROC** and **Matthews Correlation Coefficient (MCC)** are primary; accuracy/precision/recall/F1 reported too
- Fixed random seed + `requirements.txt` for reproducibility

## Results

Full table: `results/metrics.csv`

### Best model per dataset (by AUC-ROC)

| Dataset | Best model (AUC) | Runner-up (AUC) |
|---|---|---|
| CM1 | Gradient Boosting — 0.778 | Random Forest — 0.774 |
| JM1 | Random Forest — 0.758 | Gradient Boosting — 0.730 |
| KC1 | Random Forest — 0.830 | Gradient Boosting — 0.799 |
| PC1 | Random Forest — 0.896 | Gradient Boosting — 0.882 |

**Random Forest is the most robust model** (best or near-best AUC on every dataset). Full per-model AUC/MCC (with mean ± std over 10 folds) is in `results/metrics.csv`.

## Explainability

- **SHAP** summary (dot + bar) plots for Random Forest and Logistic Regression
- **Permutation feature importance** (model-agnostic, ROC-AUC based)

Figures in `results/figures/`.

## Key findings

1. **Ensemble models beat classical models.** Random Forest and Gradient Boosting achieve the highest AUC-ROC on all four datasets (0.76–0.90), consistently ahead of Logistic Regression, SVM, k-NN and Decision Tree.
2. **Random Forest is the most robust choice** — best AUC in 3 of 4 datasets (JM1, KC1, PC1) and a close second on CM1.
3. **Accuracy is misleading here.** Because defects are rare (6.9–19.3% of modules), a model can look great on accuracy while performing poorly — e.g. Decision Tree reaches 0.89 accuracy on PC1 but only 0.66 AUC. This is why **AUC and MCC** are the right metrics for defect prediction.
4. **Class imbalance matters.** SMOTE inside each fold (not before the split, to avoid leakage) keeps recall from collapsing on the minority (defective) class.
5. **Explainability reveals what drives predictions** — SHAP summary and permutation-importance plots (in `results/figures/`) show which code metrics most influence the models, making the "black box" interpretable.

## Reproduce

```bash
pip install -r requirements.txt
python main.py
```

Outputs: `results/metrics.csv` and `results/figures/*.png`.

## Structure

```
software-defect-prediction-xai/
├── main.py              # end-to-end benchmark + explainability
├── requirements.txt
├── data/                # downloaded ARFF datasets (auto-fetched)
├── src/
│   ├── data.py          # download + load + preprocess
│   ├── models.py        # classifier definitions
│   ├── evaluate.py      # 10-fold CV + SMOTE + metrics
│   └── explain.py       # SHAP + permutation importance
└── results/
    ├── metrics.csv
    └── figures/
```

## Author

Nasir Ahmad — Software Engineering (English-medium), China University of Petroleum (East China)
