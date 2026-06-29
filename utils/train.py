"""
train.py — Model training, comparison, hyperparameter tuning, and saving.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import joblib
import os
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Candidate models
# ---------------------------------------------------------------------------

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM":                 SVC(probability=True, random_state=42),
    "KNN":                 KNeighborsClassifier(),
    "Naive Bayes":         GaussianNB(),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=42),
}

# Hyperparameter grids — applied to the best model's estimator
PARAM_GRIDS = {
    "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10],
                            "model__solver": ["lbfgs", "liblinear"]},
    "Decision Tree":       {"model__max_depth": [3, 5, 7, None],
                            "model__min_samples_split": [2, 5, 10]},
    "Random Forest":       {"model__n_estimators": [50, 100, 200],
                            "model__max_depth": [None, 5, 10],
                            "model__min_samples_split": [2, 5]},
    "SVM":                 {"model__C": [0.1, 1, 10],
                            "model__kernel": ["rbf", "linear"]},
    "KNN":                 {"model__n_neighbors": [3, 5, 7, 11],
                            "model__weights": ["uniform", "distance"]},
    "Naive Bayes":         {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
    "Gradient Boosting":   {"model__n_estimators": [50, 100, 200],
                            "model__learning_rate": [0.05, 0.1, 0.2],
                            "model__max_depth": [3, 5]},
}


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def evaluate_model(model, X_test, y_test) -> dict:
    """Return a dict of standard classification metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    return {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1 Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "ROC AUC":   round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else "N/A",
    }


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------

def train_and_compare(preprocessor, X_train, X_test, y_train, y_test) -> tuple:
    """
    Train all candidate models, cross-validate, compare metrics, and return:
        results_df, best_name, best_pipeline
    """
    results = []

    for name, clf in MODELS.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)
        metrics = evaluate_model(pipe, X_test, y_test)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=5,
                                    scoring="f1", n_jobs=-1)
        metrics["CV F1 Mean"] = round(cv_scores.mean(), 4)
        metrics["CV F1 Std"]  = round(cv_scores.std(), 4)
        metrics["Model"] = name
        results.append(metrics)
        print(f"  [{name}]  Acc={metrics['Accuracy']}  F1={metrics['F1 Score']}  AUC={metrics['ROC AUC']}")

    results_df = pd.DataFrame(results).set_index("Model")
    best_name  = results_df["F1 Score"].idxmax()
    print(f"\n  ✓ Best model: {best_name}")
    return results_df, best_name


def tune_best_model(preprocessor, X_train, y_train, best_name) -> Pipeline:
    """Run GridSearchCV on the best model and return the tuned pipeline."""
    clf        = MODELS[best_name]
    param_grid = PARAM_GRIDS.get(best_name, {})
    pipe       = Pipeline([("preprocessor", preprocessor), ("model", clf)])

    if param_grid:
        grid = GridSearchCV(pipe, param_grid, cv=5, scoring="f1",
                            n_jobs=-1, verbose=0)
        grid.fit(X_train, y_train)
        print(f"  Best params: {grid.best_params_}")
        return grid.best_estimator_
    else:
        pipe.fit(X_train, y_train)
        return pipe


def save_pipeline(pipeline, disease: str, models_dir: str = "models"):
    """Save the fitted pipeline with joblib."""
    os.makedirs(models_dir, exist_ok=True)
    path = os.path.join(models_dir, f"{disease}.pkl")
    joblib.dump(pipeline, path)
    print(f"  Model saved → {path}")
    return path
