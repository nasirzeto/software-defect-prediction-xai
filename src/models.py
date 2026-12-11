"""Classifier definitions: classical vs. ensemble models."""
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


def get_models(seed=42):
    """Return a dict of classical + ensemble classifiers."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=seed),
        "SVM": SVC(random_state=seed),
        "k-NN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=seed),
    }
