"""Stratified 10-fold cross-validation with SMOTE and field-standard metrics."""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef,
)
from imblearn.over_sampling import SMOTE

METRICS = ["accuracy", "precision", "recall", "f1", "auc", "mcc"]


def _resample(X_tr, y_tr, seed=42):
    """Apply SMOTE to the training fold, with a safe fallback for tiny minorities."""
    n_min = int(y_tr.sum())
    if n_min < 2:
        return X_tr, y_tr
    try:
        k = min(5, n_min - 1)
        sm = SMOTE(k_neighbors=k, random_state=seed)
        return sm.fit_resample(X_tr, y_tr)
    except Exception:
        return X_tr, y_tr


def evaluate_model(model, X, y, cv=10, seed=42):
    """Evaluate a model with stratified k-fold CV + SMOTE; returns mean/std per metric."""
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = {m: [] for m in METRICS}
    scaler = StandardScaler()
    for tr, te in skf.split(X, y):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y.iloc[tr], y.iloc[te]
        X_tr = scaler.fit_transform(X_tr)
        X_te = scaler.transform(X_te)
        X_tr, y_tr = _resample(X_tr, y_tr, seed)
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_te)[:, 1]
        else:
            y_prob = model.decision_function(X_te)

        scores["accuracy"].append(accuracy_score(y_te, y_pred))
        scores["precision"].append(precision_score(y_te, y_pred, zero_division=0))
        scores["recall"].append(recall_score(y_te, y_pred, zero_division=0))
        scores["f1"].append(f1_score(y_te, y_pred, zero_division=0))
        scores["mcc"].append(matthews_corrcoef(y_te, y_pred))
        try:
            scores["auc"].append(roc_auc_score(y_te, y_prob))
        except ValueError:
            scores["auc"].append(np.nan)

    return {m: (float(np.nanmean(v)), float(np.nanstd(v))) for m, v in scores.items()}
