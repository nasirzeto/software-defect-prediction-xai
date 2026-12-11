"""Run the full defect-prediction benchmark + explainability analysis."""
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data import load_dataset, DATASETS
from src.models import get_models
from src.evaluate import evaluate_model, _resample
from src.explain import plot_shap, plot_permutation_importance
from sklearn.model_selection import train_test_split

SEED = 42
ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(ROOT, "results")
FIG_DIR = os.path.join(RESULT_DIR, "figures")


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    models = get_models(SEED)

    rows = []
    for ds in DATASETS:
        print(f"\n=== {ds} ===")
        X, y = load_dataset(ds)
        print(f"  samples={len(X)}  features={X.shape[1]}  defective rate={y.mean():.3f}")
        for mname, model in models.items():
            t0 = time.time()
            res = evaluate_model(model, X, y, cv=10, seed=SEED)
            print(f"  {mname:20s} AUC={res['auc'][0]:.3f}  MCC={res['mcc'][0]:.3f}  "
                  f"F1={res['f1'][0]:.3f}  ({time.time() - t0:.1f}s)")
            rows.append({
                "dataset": ds, "model": mname,
                "accuracy_mean": res["accuracy"][0], "accuracy_std": res["accuracy"][1],
                "precision_mean": res["precision"][0], "precision_std": res["precision"][1],
                "recall_mean": res["recall"][0], "recall_std": res["recall"][1],
                "f1_mean": res["f1"][0], "f1_std": res["f1"][1],
                "auc_mean": res["auc"][0], "auc_std": res["auc"][1],
                "mcc_mean": res["mcc"][0], "mcc_std": res["mcc"][1],
            })

    pd.DataFrame(rows).to_csv(os.path.join(RESULT_DIR, "metrics.csv"), index=False)
    print("\nSaved results/metrics.csv")

    # ---- Explainability on CM1 (representative) ----
    print("\n=== Explainability (CM1) ===")
    X, y = load_dataset("CM1")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    X_tr_r, y_tr_r = _resample(X_tr, y_tr, SEED)
    fnames = list(X.columns)
    for mname in ["Random Forest", "Logistic Regression"]:
        model = get_models(SEED)[mname]
        model.fit(X_tr_r, y_tr_r)
        plot_shap(model, X_tr_r, X_te, fnames, FIG_DIR, mname)
        plot_permutation_importance(model, X_te, y_te, fnames, FIG_DIR, mname)
    print("Saved explainability figures to results/figures/")


if __name__ == "__main__":
    main()
