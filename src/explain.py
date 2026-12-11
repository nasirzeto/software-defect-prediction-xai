"""Explainability: SHAP plots and permutation feature importance."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.inspection import permutation_importance


def plot_shap(model, X_train, X_test, feature_names, out_dir, model_name, seed=42):
    """Generate SHAP summary (dot + bar) plots for tree/linear models."""
    os.makedirs(out_dir, exist_ok=True)
    X_sample = X_test.iloc[:200]
    try:
        if model_name in ("Random Forest", "Gradient Boosting", "Decision Tree"):
            explainer = shap.TreeExplainer(model)
        elif model_name == "Logistic Regression":
            explainer = shap.LinearExplainer(model, X_train)
        else:
            return  # KernelExplainer is slow; permutation importance covers these
        shap_values = explainer.shap_values(X_sample)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        tag = model_name.replace(" ", "_")
        plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_summary_{tag}.png"), dpi=150, bbox_inches="tight")
        plt.close()

        plt.figure()
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"shap_bar_{tag}.png"), dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"  SHAP error for {model_name}: {e}")


def plot_permutation_importance(model, X_test, y_test, feature_names, out_dir, model_name):
    """Permutation feature importance (model-agnostic) bar plot."""
    os.makedirs(out_dir, exist_ok=True)
    try:
        r = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc")
        order = np.argsort(r.importances_mean)[::-1][:15]
        names = [feature_names[i] for i in order][::-1]
        means = r.importances_mean[order][::-1]
        stds = r.importances_std[order][::-1]

        plt.figure(figsize=(8, 6))
        plt.barh(names, means, xerr=stds, color="#1f77b4")
        plt.xlabel("Mean importance (ROC-AUC)")
        plt.title(f"Permutation importance — {model_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"perm_importance_{model_name.replace(' ', '_')}.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()
    except Exception as e:
        print(f"  permutation-importance error for {model_name}: {e}")
