"""
preprocessing.py — Reusable preprocessing utilities for all disease pipelines.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import warnings
warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Dataset-specific loaders / cleaners
# ---------------------------------------------------------------------------

def load_diabetes(path: str) -> tuple:
    """Load and lightly validate the Pima diabetes dataset."""
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    # Zero-coded missingness in physiological columns
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    for col in zero_cols:
        df[col] = df[col].replace(0, np.nan)
    target = "Outcome"
    return df, target


def load_heart(path: str) -> tuple:
    """Load the UCI Heart Disease dataset (multi-centre version)."""
    df = pd.read_csv(path)
    df = df.drop(columns=["id", "dataset"], errors="ignore")
    df = df.drop_duplicates()
    # Binary target: 0 = no disease, 1 = disease
    df["target"] = (df["num"] > 0).astype(int)
    df = df.drop(columns=["num"])
    # Standardise boolean-coded columns
    for col in ["fbs", "exang"]:
        if col in df.columns:
            df[col] = df[col].map({"TRUE": 1, "FALSE": 0, True: 1, False: 0})
    target = "target"
    return df, target


def load_liver(path: str) -> tuple:
    """Load the Indian Liver Patient dataset."""
    df = pd.read_csv(path)
    df = df.drop_duplicates()
    # 1 = liver patient, 2 = no disease → convert to binary 0/1
    df["Dataset"] = df["Dataset"].map({1: 1, 2: 0})
    target = "Dataset"
    return df, target


def load_kidney(path: str) -> tuple:
    """Load the Chronic Kidney Disease dataset."""
    df = pd.read_csv(path)
    df = df.drop(columns=["id"], errors="ignore")
    df = df.drop_duplicates()
    # Strip stray whitespace in object columns
    for col in df.select_dtypes("object").columns:
        df[col] = df[col].str.strip()
    # Standardise known categorical values
    replacements = {
        "\tno": "no", "\tyes": "yes", "\tckd": "ckd",
        "ckd\t": "ckd", " ckd": "ckd"
    }
    df = df.replace(replacements)
    # Numeric columns stored as object due to mixed entries
    num_cols = ["pcv", "wc", "rc"]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Binary target
    df["classification"] = df["classification"].map({"ckd": 1, "notckd": 0})
    target = "classification"
    return df, target


# ---------------------------------------------------------------------------
# Generic preprocessing pipeline builder
# ---------------------------------------------------------------------------

def build_preprocessor(df: pd.DataFrame, target: str) -> ColumnTransformer:
    """
    Automatically detect numeric and categorical columns and build a
    ColumnTransformer that imputes + scales / encodes appropriately.
    """
    X = df.drop(columns=[target])
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    transformers = []

    if num_cols:
        num_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", cat_pipeline, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers)
    return preprocessor, num_cols, cat_cols


def prepare_data(df: pd.DataFrame, target: str, test_size: float = 0.2,
                 random_state: int = 42):
    """Split into train / test sets; return X, y splits and feature names."""
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def get_feature_names(preprocessor, num_cols, cat_cols) -> list:
    """Recover feature names after fitting the ColumnTransformer."""
    feature_names = list(num_cols)
    if cat_cols:
        ohe = preprocessor.named_transformers_["cat"]["encoder"]
        feature_names += list(ohe.get_feature_names_out(cat_cols))
    return feature_names
