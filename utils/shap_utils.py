"""
shap_utils.py — SHAP-based (or fallback permutation-based) feature importance
                and plain-English explanation utilities.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import os

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


# ---------------------------------------------------------------------------
# SHAP summary / bar plots
# ---------------------------------------------------------------------------

def compute_shap_values(pipeline, X_train_raw: pd.DataFrame):
    """
    Compute SHAP values using the pipeline's preprocessor + model.
    Returns (shap_values, X_transformed_df, feature_names).
    """
    preprocessor  = pipeline.named_steps["preprocessor"]
    model         = pipeline.named_steps["model"]
    X_transformed = preprocessor.transform(X_train_raw)

    # Recover feature names
    feature_names = _get_feature_names(preprocessor, X_train_raw)

    try:
        explainer    = shap.TreeExplainer(model)
        shap_values  = explainer.shap_values(X_transformed)
        # For binary classifiers TreeExplainer returns list of two arrays
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
    except Exception:
        explainer   = shap.KernelExplainer(model.predict_proba,
                                            shap.sample(X_transformed, 50))
        shap_values = explainer.shap_values(X_transformed[:100])
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    X_df = pd.DataFrame(X_transformed, columns=feature_names)
    return shap_values, X_df, feature_names


def plot_shap_summary(shap_values, X_df, disease: str, output_dir: str = "outputs"):
    """Save a SHAP beeswarm summary plot."""
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_df, show=False)
    plt.title(f"SHAP Summary — {disease.title()} Disease")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{disease}_shap_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  SHAP summary saved → {path}")


def plot_shap_bar(shap_values, feature_names: list, disease: str,
                  output_dir: str = "outputs"):
    """Save a SHAP mean-absolute bar chart."""
    os.makedirs(output_dir, exist_ok=True)
    mean_abs = np.abs(shap_values).mean(axis=0)
    idx      = np.argsort(mean_abs)[::-1][:15]
    top_feat = [feature_names[i] for i in idx]
    top_vals = mean_abs[idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_feat[::-1], top_vals[::-1], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Feature Importance (SHAP) — {disease.title()} Disease")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{disease}_shap_bar.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  SHAP bar chart saved → {path}")


# ---------------------------------------------------------------------------
# Fallback: permutation-based feature importance
# ---------------------------------------------------------------------------

def plot_permutation_importance(pipeline, X_test_raw: pd.DataFrame,
                                y_test, disease: str, output_dir: str = "outputs"):
    """Permutation importance as fallback when SHAP is unavailable."""
    from sklearn.inspection import permutation_importance
    os.makedirs(output_dir, exist_ok=True)
    result = permutation_importance(pipeline, X_test_raw, y_test,
                                    n_repeats=10, random_state=42,
                                    scoring="f1")
    feat_names = X_test_raw.columns.tolist()
    idx = np.argsort(result.importances_mean)[::-1][:15]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh([feat_names[i] for i in idx][::-1],
            result.importances_mean[idx][::-1], color="#4C72B0")
    ax.set_xlabel("Mean Permutation Importance")
    ax.set_title(f"Feature Importance — {disease.title()} Disease")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{disease}_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Importance chart saved → {path}")

    return {feat_names[i]: round(result.importances_mean[i], 4) for i in idx}


# ---------------------------------------------------------------------------
# Plain-English explanation
# ---------------------------------------------------------------------------

def explain_prediction(pipeline, input_dict: dict, feature_importance: dict,
                        disease: str) -> str:
    """
    Generate a plain-English explanation of what drove a prediction.
    Uses permutation-ranked features when SHAP is unavailable.
    """
    import pandas as pd
    df   = pd.DataFrame([input_dict])
    pred = int(pipeline.predict(df)[0])
    prob = float(pipeline.predict_proba(df)[0][1])

    label  = "POSITIVE (disease detected)" if pred == 1 else "NEGATIVE (no disease)"
    lines  = [
        f"=== {disease.upper()} PREDICTION EXPLANATION ===",
        f"Outcome  : {label}",
        f"Confidence: {prob:.1%}",
        "",
        "Top features influencing this prediction:",
    ]

    # Pull top-5 most important features and comment on patient's value
    top_features = list(feature_importance.items())[:5]
    for feat, importance in top_features:
        if feat in input_dict:
            val = input_dict[feat]
            lines.append(f"  • {feat} = {val}  (importance: {importance:.4f})")

    lines += [
        "",
        "Note: Higher importance means the feature had more influence on the",
        "model's decision. Values outside normal ranges may increase risk.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# _get_feature_names helper
# ---------------------------------------------------------------------------

def _get_feature_names(preprocessor, X_raw: pd.DataFrame) -> list:
    num_cols = X_raw.select_dtypes(include="number").columns.tolist()
    cat_cols = X_raw.select_dtypes(include=["object", "category"]).columns.tolist()
    feature_names = list(num_cols)
    if cat_cols and "cat" in preprocessor.named_transformers_:
        ohe = preprocessor.named_transformers_["cat"]["encoder"]
        feature_names += list(ohe.get_feature_names_out(cat_cols))
    return feature_names
