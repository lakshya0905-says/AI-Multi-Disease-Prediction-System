"""
run_training.py
===============
End-to-end training script for all four disease prediction pipelines.
Run from the project root:
    python run_training.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report,
                             ConfusionMatrixDisplay, roc_curve, auc)

warnings.filterwarnings("ignore")

# Make utils importable when run from project root
sys.path.insert(0, os.path.dirname(__file__))

from utils.preprocessing import (load_diabetes, load_heart, load_liver,
                                  load_kidney, build_preprocessor, prepare_data,
                                  get_feature_names)
from utils.train import train_and_compare, tune_best_model, save_pipeline, evaluate_model
from utils.shap_utils import (plot_permutation_importance, explain_prediction,
                               SHAP_AVAILABLE)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE      = os.path.dirname(__file__)
DATA_DIR  = os.path.join(BASE, "datasets")
MODEL_DIR = os.path.join(BASE, "models")
OUT_DIR   = os.path.join(BASE, "outputs")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")


# ===========================================================================
# HELPER — EDA plots
# ===========================================================================

def run_eda(df: pd.DataFrame, target: str, disease: str):
    """Generate and save a battery of EDA plots for one disease dataset."""
    print(f"  Running EDA for {disease} ...")
    num_cols = df.drop(columns=[target]).select_dtypes(include="number").columns.tolist()
    cat_cols = df.drop(columns=[target]).select_dtypes(include=["object","category"]).columns.tolist()

    # ── 1. Target distribution ──────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 4))
    df[target].value_counts().plot(kind="bar", ax=ax, color=["#4C72B0","#DD8452"])
    ax.set_title(f"Target Distribution — {disease.title()}")
    ax.set_xlabel("Class"); ax.set_ylabel("Count")
    plt.tight_layout()
    _save(fig, f"{disease}_target_dist")

    # ── 2. Histograms ────────────────────────────────────────────────────────
    if num_cols:
        n = len(num_cols)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = np.array(axes).flatten()
        for i, col in enumerate(num_cols):
            axes[i].hist(df[col].dropna(), bins=30, color="#4C72B0", edgecolor="white")
            axes[i].set_title(col, fontsize=9)
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        fig.suptitle(f"Histograms — {disease.title()}", y=1.02)
        plt.tight_layout()
        _save(fig, f"{disease}_histograms")

    # ── 3. Boxplots ──────────────────────────────────────────────────────────
    if num_cols:
        n = len(num_cols)
        cols = min(4, n)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
        axes = np.array(axes).flatten()
        for i, col in enumerate(num_cols):
            df.boxplot(column=col, by=target, ax=axes[i])
            axes[i].set_title(col, fontsize=9)
            axes[i].set_xlabel("")
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        plt.suptitle(f"Boxplots by Target — {disease.title()}")
        plt.tight_layout()
        _save(fig, f"{disease}_boxplots")

    # ── 4. Correlation heatmap ───────────────────────────────────────────────
    if num_cols:
        corr_df = df[num_cols + [target]].copy()
        corr_df[target] = pd.to_numeric(corr_df[target], errors="coerce")
        fig, ax = plt.subplots(figsize=(max(8, len(num_cols)), max(6, len(num_cols)-2)))
        sns.heatmap(corr_df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                    ax=ax, linewidths=0.5)
        ax.set_title(f"Correlation Heatmap — {disease.title()}")
        plt.tight_layout()
        _save(fig, f"{disease}_heatmap")

    # ── 5. Count plots for categoricals ──────────────────────────────────────
    for col in cat_cols[:4]:
        fig, ax = plt.subplots(figsize=(6, 4))
        order = df[col].value_counts().index
        sns.countplot(data=df, x=col, hue=target, order=order, ax=ax)
        ax.set_title(f"{col} vs {target} — {disease.title()}")
        plt.tight_layout()
        _save(fig, f"{disease}_count_{col}")


def _save(fig, name: str):
    path = os.path.join(OUT_DIR, f"{name}.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# HELPER — detailed evaluation plots
# ===========================================================================

def plot_model_comparison(results_df: pd.DataFrame, disease: str):
    """Bar chart comparing all models on key metrics."""
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    plot_df = results_df[metrics].copy()
    ax = plot_df.plot(kind="bar", figsize=(12, 5), colormap="tab10", edgecolor="white")
    ax.set_title(f"Model Comparison — {disease.title()}")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    _save(ax.get_figure(), f"{disease}_model_comparison")


def plot_confusion(pipeline, X_test, y_test, disease: str):
    """Confusion matrix heatmap."""
    y_pred = pipeline.predict(X_test)
    cm     = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {disease.title()}")
    plt.tight_layout()
    _save(fig, f"{disease}_confusion_matrix")


def plot_roc(pipeline, X_test, y_test, disease: str):
    """ROC curve."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0,1], [0,1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {disease.title()}")
    ax.legend()
    plt.tight_layout()
    _save(fig, f"{disease}_roc_curve")


# ===========================================================================
# PIPELINE — one disease
# ===========================================================================

def run_pipeline(df: pd.DataFrame, target: str, disease: str,
                 sample_input: dict):
    print(f"\n{'='*60}")
    print(f"  DISEASE : {disease.upper()}")
    print(f"{'='*60}")

    # ── EDA ─────────────────────────────────────────────────────────────────
    print("\n[1] Exploratory Data Analysis")
    print(f"  Shape   : {df.shape}")
    print(f"  Columns : {df.columns.tolist()}")
    print(f"  Missing :\n{df.isnull().sum()[df.isnull().sum()>0]}")
    print(f"  Target distribution:\n{df[target].value_counts().to_string()}")
    run_eda(df, target, disease)

    # ── Preprocessing ────────────────────────────────────────────────────────
    print("\n[2] Preprocessing")
    preprocessor, num_cols, cat_cols = build_preprocessor(df, target)
    print(f"  Numeric features  : {num_cols}")
    print(f"  Categorical feats : {cat_cols}")
    X_train, X_test, y_train, y_test = prepare_data(df, target)
    print(f"  Train size: {len(X_train)} | Test size: {len(X_test)}")

    # ── Train & Compare ──────────────────────────────────────────────────────
    print("\n[3] Training & Comparing Models")
    results_df, best_name = train_and_compare(preprocessor, X_train, X_test, y_train, y_test)
    print("\n  Full comparison table:")
    print(results_df[["Accuracy","Precision","Recall","F1 Score","ROC AUC"]].to_string())
    plot_model_comparison(results_df, disease)

    # ── Tune Best ────────────────────────────────────────────────────────────
    print(f"\n[4] Hyperparameter Tuning — {best_name}")
    best_pipeline = tune_best_model(preprocessor, X_train, y_train, best_name)

    # ── Final Evaluation ─────────────────────────────────────────────────────
    print("\n[5] Final Evaluation")
    final_metrics = evaluate_model(best_pipeline, X_test, y_test)
    for k, v in final_metrics.items():
        print(f"  {k}: {v}")
    y_pred = best_pipeline.predict(X_test)
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    plot_confusion(best_pipeline, X_test, y_test, disease)
    plot_roc(best_pipeline, X_test, y_test, disease)

    # ── Save ─────────────────────────────────────────────────────────────────
    print("\n[6] Saving Pipeline")
    save_pipeline(best_pipeline, disease, MODEL_DIR)

    # ── Feature Importance / SHAP ────────────────────────────────────────────
    print("\n[7] Feature Importance")
    fi = plot_permutation_importance(best_pipeline, X_test, y_test, disease, OUT_DIR)

    # ── Sample Prediction ────────────────────────────────────────────────────
    print("\n[8] Sample Prediction")
    from utils.predict import predict_single
    result = predict_single(best_pipeline, sample_input)
    print(f"  Input    : {sample_input}")
    print(f"  Result   : {result}")
    explanation = explain_prediction(best_pipeline, sample_input, fi, disease)
    print(f"\n{explanation}")

    return best_pipeline, results_df


# ===========================================================================
# MAIN
# ===========================================================================

if __name__ == "__main__":

    # ── DIABETES ─────────────────────────────────────────────────────────────
    df_diab, tgt_diab = load_diabetes(os.path.join(DATA_DIR, "diabetes.csv"))
    sample_diab = {
        "Pregnancies": 2, "Glucose": 138, "BloodPressure": 80,
        "SkinThickness": 30, "Insulin": 100.0, "BMI": 32.5,
        "DiabetesPedigreeFunction": 0.5, "Age": 40
    }
    run_pipeline(df_diab, tgt_diab, "diabetes", sample_diab)

    # ── HEART ────────────────────────────────────────────────────────────────
    df_heart, tgt_heart = load_heart(os.path.join(DATA_DIR, "heart.csv"))
    sample_heart = {
        "age": 55, "sex": "Male", "cp": "asymptomatic",
        "trestbps": 140.0, "chol": 250.0, "fbs": 0,
        "restecg": "normal", "thalch": 145.0, "exang": 1,
        "oldpeak": 1.5, "slope": "flat", "ca": 1.0, "thal": "normal"
    }
    run_pipeline(df_heart, tgt_heart, "heart", sample_heart)

    # ── LIVER ────────────────────────────────────────────────────────────────
    df_liver, tgt_liver = load_liver(os.path.join(DATA_DIR, "liver.csv"))
    sample_liver = {
        "Age": 50, "Gender": "Male", "Total_Bilirubin": 1.2,
        "Direct_Bilirubin": 0.4, "Alkaline_Phosphotase": 230,
        "Alamine_Aminotransferase": 45, "Aspartate_Aminotransferase": 40,
        "Total_Protiens": 6.5, "Albumin": 3.2, "Albumin_and_Globulin_Ratio": 0.9
    }
    run_pipeline(df_liver, tgt_liver, "liver", sample_liver)

    # ── KIDNEY ───────────────────────────────────────────────────────────────
    df_kidney, tgt_kidney = load_kidney(os.path.join(DATA_DIR, "kidney.csv"))
    sample_kidney = {
        "age": 45.0, "bp": 80.0, "sg": 1.02, "al": 1.0, "su": 0.0,
        "rbc": "normal", "pc": "normal", "pcc": "notpresent",
        "ba": "notpresent", "bgr": 121.0, "bu": 36.0, "sc": 1.2,
        "sod": 135.0, "pot": 4.5, "hemo": 15.0, "pcv": 44.0,
        "wc": 7800.0, "rc": 5.2, "htn": "yes", "dm": "no",
        "cad": "no", "appet": "good", "pe": "no", "ane": "no"
    }
    run_pipeline(df_kidney, tgt_kidney, "kidney", sample_kidney)

    print("\n" + "="*60)
    print("  ALL PIPELINES COMPLETE")
    print("  Models saved in   : models/")
    print("  Plots saved in    : outputs/")
    print("="*60)
