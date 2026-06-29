"""
predict.py — Load a saved pipeline and make predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
import os


def load_pipeline(disease: str, models_dir: str = "models"):
    """Load a disease pipeline from disk."""
    path = os.path.join(models_dir, f"{disease}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No saved model found at {path}. Train first.")
    return joblib.load(path)


def predict_single(pipeline, input_dict: dict) -> dict:
    """
    Make a prediction for a single patient.

    Parameters
    ----------
    pipeline   : fitted sklearn Pipeline
    input_dict : dict mapping feature name → value

    Returns
    -------
    dict with keys: prediction (int), probability (float), label (str)
    """
    df = pd.DataFrame([input_dict])
    pred      = int(pipeline.predict(df)[0])
    prob      = float(pipeline.predict_proba(df)[0][1])
    label     = "Positive (Disease Detected)" if pred == 1 else "Negative (No Disease)"
    return {"prediction": pred, "probability": round(prob, 4), "label": label}


def predict_batch(pipeline, df: pd.DataFrame) -> pd.DataFrame:
    """
    Make predictions for a batch of patients.
    Returns the original dataframe with appended Prediction and Probability columns.
    """
    preds = pipeline.predict(df)
    probs = pipeline.predict_proba(df)[:, 1]
    result = df.copy()
    result["Prediction"]  = preds
    result["Probability"] = probs.round(4)
    result["Label"]       = result["Prediction"].map(
        {1: "Positive (Disease)", 0: "Negative (No Disease)"}
    )
    return result
