"""
build_notebook.py — Programmatically create complete_eda.ipynb
"""

import json, os

BASE = os.path.dirname(os.path.abspath(__file__))

def cell(source, kind="code"):
    return {
        "cell_type": kind,
        "metadata": {},
        "source": source if isinstance(source, list) else [source],
        **({"outputs": [], "execution_count": None} if kind == "code" else {})
    }

def md(text):
    return cell(text, "markdown")

def code(lines):
    return cell(lines if isinstance(lines, list) else lines.split("\n"), "code")


cells = []

# ─── Title ────────────────────────────────────────────────────────────────────
cells.append(md("# AI-Powered Multi-Disease Prediction System\n## Complete EDA & Model Analysis Notebook\n\nThis notebook covers end-to-end Exploratory Data Analysis, preprocessing, model training, evaluation, and feature importance for four diseases:\n- Diabetes\n- Heart Disease\n- Liver Disease\n- Kidney Disease"))

# ─── Setup ────────────────────────────────────────────────────────────────────
cells.append(md("---\n## 0. Setup & Imports"))
cells.append(code("""import os, sys, warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, roc_curve, auc,
                             accuracy_score, f1_score)
from sklearn.model_selection import cross_val_score
import joblib

sns.set_theme(style='whitegrid', palette='muted')
sys.path.insert(0, '..')
from utils.preprocessing import *
from utils.train import *
from utils.predict import *
from utils.shap_utils import *

BASE      = os.path.abspath('..')
DATA_DIR  = os.path.join(BASE, 'datasets')
MODEL_DIR = os.path.join(BASE, 'models')
OUT_DIR   = os.path.join(BASE, 'outputs')
print('Setup complete.')"""))

# ─── Per-disease helper function ──────────────────────────────────────────────
cells.append(md("---\n## 1. Data Loading & Overview Helper"))
cells.append(code("""def dataset_overview(df, target, name):
    print(f'\\n=== {name.upper()} ===')
    print(f'Shape      : {df.shape}')
    print(f'Target     : {target}')
    print(f'\\nDtypes:\\n{df.dtypes}')
    print(f'\\nMissing values:\\n{df.isnull().sum()[df.isnull().sum()>0]}')
    print(f'\\nDuplicates : {df.duplicated().sum()}')
    print(f'\\nStatistical Summary:')
    display(df.describe())
    print(f'\\nClass Distribution:\\n{df[target].value_counts()}')"""))

# ─── DIABETES ─────────────────────────────────────────────────────────────────
cells.append(md("---\n## 2. Diabetes Dataset\n### 2.1 Load & Overview"))
cells.append(code("""df_diab, tgt = load_diabetes(os.path.join(DATA_DIR, 'diabetes.csv'))
dataset_overview(df_diab, tgt, 'Diabetes')"""))

cells.append(md("### 2.2 EDA — Diabetes"))
cells.append(code("""# Target distribution
fig, ax = plt.subplots(figsize=(5,4))
df_diab[tgt].value_counts().plot(kind='bar', ax=ax, color=['#4C72B0','#DD8452'])
ax.set_title('Diabetes — Target Distribution')
ax.set_xticklabels(['No Diabetes','Diabetes'], rotation=0)
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Histograms
num_cols = df_diab.drop(columns=[tgt]).select_dtypes('number').columns.tolist()
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.flatten(), num_cols):
    ax.hist(df_diab[col].dropna(), bins=30, color='#4C72B0', edgecolor='white')
    ax.set_title(col)
plt.suptitle('Diabetes — Histograms', y=1.02)
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Correlation heatmap
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(df_diab.corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
ax.set_title('Diabetes — Correlation Heatmap')
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Boxplots vs target
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.flatten(), num_cols):
    df_diab.boxplot(column=col, by=tgt, ax=ax)
    ax.set_title(col); ax.set_xlabel('')
plt.suptitle('Diabetes — Feature Boxplots by Class')
plt.tight_layout(); plt.show()"""))

cells.append(md("### 2.3 Model Results — Diabetes"))
cells.append(code("""pipe_diab = load_pipeline('diabetes', MODEL_DIR)
X_train_d, X_test_d, y_train_d, y_test_d = prepare_data(df_diab, tgt)

y_pred = pipe_diab.predict(X_test_d)
print(classification_report(y_test_d, y_pred))

# Confusion matrix
fig, ax = plt.subplots(figsize=(5,4))
ConfusionMatrixDisplay(confusion_matrix(y_test_d, y_pred)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Diabetes — Confusion Matrix')
plt.tight_layout(); plt.show()"""))

cells.append(code("""# ROC curve
y_prob = pipe_diab.predict_proba(X_test_d)[:,1]
fpr, tpr, _ = roc_curve(y_test_d, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.3f}')
plt.plot([0,1],[0,1],'k--',lw=1)
plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('Diabetes — ROC Curve')
plt.legend(); plt.tight_layout(); plt.show()"""))

# ─── HEART ────────────────────────────────────────────────────────────────────
cells.append(md("---\n## 3. Heart Disease Dataset\n### 3.1 Load & Overview"))
cells.append(code("""df_heart, tgt_h = load_heart(os.path.join(DATA_DIR, 'heart.csv'))
dataset_overview(df_heart, tgt_h, 'Heart Disease')"""))

cells.append(md("### 3.2 EDA — Heart"))
cells.append(code("""# Target distribution
fig, ax = plt.subplots(figsize=(5,4))
df_heart[tgt_h].value_counts().plot(kind='bar', ax=ax, color=['#4C72B0','#DD8452'])
ax.set_title('Heart — Target Distribution')
ax.set_xticklabels(['No Disease','Disease'], rotation=0)
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Categorical countplots
cat_cols_h = df_heart.select_dtypes('object').columns.tolist()
fig, axes = plt.subplots(1, min(3,len(cat_cols_h)), figsize=(15, 5))
for ax, col in zip(np.array(axes).flatten(), cat_cols_h[:3]):
    sns.countplot(data=df_heart, x=col, hue=tgt_h, ax=ax)
    ax.set_title(col)
plt.suptitle('Heart — Categorical Features vs Target')
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Correlation heatmap (numerics only)
num_h = df_heart.select_dtypes('number').columns.tolist()
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(df_heart[num_h].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
ax.set_title('Heart — Correlation Heatmap')
plt.tight_layout(); plt.show()"""))

cells.append(md("### 3.3 Model Results — Heart"))
cells.append(code("""pipe_heart = load_pipeline('heart', MODEL_DIR)
X_train_h, X_test_h, y_train_h, y_test_h = prepare_data(df_heart, tgt_h)

y_pred_h = pipe_heart.predict(X_test_h)
print(classification_report(y_test_h, y_pred_h))

fig, ax = plt.subplots(figsize=(5,4))
ConfusionMatrixDisplay(confusion_matrix(y_test_h, y_pred_h)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Heart — Confusion Matrix')
plt.tight_layout(); plt.show()"""))

cells.append(code("""y_prob_h = pipe_heart.predict_proba(X_test_h)[:,1]
fpr_h, tpr_h, _ = roc_curve(y_test_h, y_prob_h)
roc_auc_h = auc(fpr_h, tpr_h)
plt.figure(figsize=(6,5))
plt.plot(fpr_h, tpr_h, lw=2, label=f'AUC = {roc_auc_h:.3f}')
plt.plot([0,1],[0,1],'k--')
plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('Heart — ROC Curve')
plt.legend(); plt.tight_layout(); plt.show()"""))

# ─── LIVER ────────────────────────────────────────────────────────────────────
cells.append(md("---\n## 4. Liver Disease Dataset\n### 4.1 Load & Overview"))
cells.append(code("""df_liver, tgt_l = load_liver(os.path.join(DATA_DIR, 'liver.csv'))
dataset_overview(df_liver, tgt_l, 'Liver Disease')"""))

cells.append(md("### 4.2 EDA — Liver"))
cells.append(code("""# Target
fig, ax = plt.subplots(figsize=(5,4))
df_liver[tgt_l].value_counts().plot(kind='bar', ax=ax, color=['#4C72B0','#DD8452'])
ax.set_title('Liver — Target Distribution')
ax.set_xticklabels(['No Liver Disease','Liver Disease'], rotation=0)
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Gender vs target
fig, ax = plt.subplots(figsize=(6,4))
sns.countplot(data=df_liver, x='Gender', hue=tgt_l, ax=ax)
ax.set_title('Liver — Gender vs Target')
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Heatmap
num_l = df_liver.select_dtypes('number').columns.tolist()
fig, ax = plt.subplots(figsize=(10,8))
sns.heatmap(df_liver[num_l].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
ax.set_title('Liver — Correlation Heatmap')
plt.tight_layout(); plt.show()"""))

cells.append(md("### 4.3 Model Results — Liver"))
cells.append(code("""pipe_liver = load_pipeline('liver', MODEL_DIR)
X_train_l, X_test_l, y_train_l, y_test_l = prepare_data(df_liver, tgt_l)

y_pred_l = pipe_liver.predict(X_test_l)
print(classification_report(y_test_l, y_pred_l))

fig, ax = plt.subplots(figsize=(5,4))
ConfusionMatrixDisplay(confusion_matrix(y_test_l, y_pred_l)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Liver — Confusion Matrix')
plt.tight_layout(); plt.show()"""))

# ─── KIDNEY ───────────────────────────────────────────────────────────────────
cells.append(md("---\n## 5. Kidney Disease Dataset\n### 5.1 Load & Overview"))
cells.append(code("""df_kidney, tgt_k = load_kidney(os.path.join(DATA_DIR, 'kidney.csv'))
dataset_overview(df_kidney, tgt_k, 'Kidney Disease')"""))

cells.append(md("### 5.2 EDA — Kidney"))
cells.append(code("""# Target
fig, ax = plt.subplots(figsize=(5,4))
df_kidney[tgt_k].value_counts().plot(kind='bar', ax=ax, color=['#4C72B0','#DD8452'])
ax.set_title('Kidney — Target Distribution')
ax.set_xticklabels(['No CKD','CKD'], rotation=0)
plt.tight_layout(); plt.show()"""))

cells.append(code("""# Numeric histograms
num_k = df_kidney.select_dtypes('number').columns.tolist()
n = len(num_k)
fig, axes = plt.subplots((n+3)//4, 4, figsize=(16, ((n+3)//4)*3))
for ax, col in zip(axes.flatten(), num_k):
    ax.hist(df_kidney[col].dropna(), bins=25, color='#4C72B0', edgecolor='white')
    ax.set_title(col, fontsize=8)
for ax in axes.flatten()[n:]:
    ax.set_visible(False)
plt.suptitle('Kidney — Numeric Feature Distributions')
plt.tight_layout(); plt.show()"""))

cells.append(md("### 5.3 Model Results — Kidney"))
cells.append(code("""pipe_kidney = load_pipeline('kidney', MODEL_DIR)
X_train_k, X_test_k, y_train_k, y_test_k = prepare_data(df_kidney, tgt_k)

y_pred_k = pipe_kidney.predict(X_test_k)
print(classification_report(y_test_k, y_pred_k))

fig, ax = plt.subplots(figsize=(5,4))
ConfusionMatrixDisplay(confusion_matrix(y_test_k, y_pred_k)).plot(ax=ax, cmap='Blues', colorbar=False)
ax.set_title('Kidney — Confusion Matrix')
plt.tight_layout(); plt.show()"""))

# ─── Summary ──────────────────────────────────────────────────────────────────
cells.append(md("---\n## 6. Model Performance Summary"))
cells.append(code("""summary = {
    'Diabetes':     evaluate_model(pipe_diab,   X_test_d, y_test_d),
    'Heart':        evaluate_model(pipe_heart,  X_test_h, y_test_h),
    'Liver':        evaluate_model(pipe_liver,  X_test_l, y_test_l),
    'Kidney':       evaluate_model(pipe_kidney, X_test_k, y_test_k),
}
summary_df = pd.DataFrame(summary).T
print(summary_df)

ax = summary_df[['Accuracy','F1 Score','ROC AUC']].plot(kind='bar', figsize=(10,5), colormap='tab10')
ax.set_title('All Diseases — Key Metrics Comparison')
ax.set_ylim(0, 1.05)
ax.legend(loc='lower right')
plt.xticks(rotation=0)
plt.tight_layout(); plt.show()"""))

cells.append(md("---\n## 7. Feature Importance Plots"))
cells.append(code("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
disease_names = ['diabetes', 'heart', 'liver', 'kidney']
for ax, name in zip(axes.flatten(), disease_names):
    path = os.path.join(OUT_DIR, f'{name}_feature_importance.png')
    if os.path.exists(path):
        img = plt.imread(path)
        ax.imshow(img)
        ax.axis('off')
        ax.set_title(f'{name.title()} — Feature Importance')
plt.suptitle('Feature Importance Across All Diseases', y=1.02)
plt.tight_layout(); plt.show()"""))

cells.append(md("---\n## 8. Sample Prediction Demo"))
cells.append(code("""from utils.predict import predict_single

samples = {
    'Diabetes': (pipe_diab, {'Pregnancies':2,'Glucose':138,'BloodPressure':80,
                              'SkinThickness':30,'Insulin':100.0,'BMI':32.5,
                              'DiabetesPedigreeFunction':0.5,'Age':40}),
    'Heart':    (pipe_heart, {'age':55,'sex':'Male','cp':'asymptomatic',
                              'trestbps':140.0,'chol':250.0,'fbs':0,
                              'restecg':'normal','thalch':145.0,'exang':1,
                              'oldpeak':1.5,'slope':'flat','ca':1.0,'thal':'normal'}),
    'Liver':    (pipe_liver, {'Age':50,'Gender':'Male','Total_Bilirubin':1.2,
                              'Direct_Bilirubin':0.4,'Alkaline_Phosphotase':230,
                              'Alamine_Aminotransferase':45,'Aspartate_Aminotransferase':40,
                              'Total_Protiens':6.5,'Albumin':3.2,'Albumin_and_Globulin_Ratio':0.9}),
}
for disease, (pipe, inp) in samples.items():
    result = predict_single(pipe, inp)
    print(f'{disease:10} → {result[\"label\"]}  (p={result[\"probability\"]})')"""))

cells.append(md("---\n## End of Notebook\n\nAll models, plots, and explanations are saved in the `models/` and `outputs/` directories."))

# ─── Write notebook ───────────────────────────────────────────────────────────
nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    },
    "cells": cells
}

nb_dir  = os.path.join(BASE, "notebooks")
os.makedirs(nb_dir, exist_ok=True)
nb_path = os.path.join(nb_dir, "complete_eda.ipynb")
with open(nb_path, "w") as f:
    json.dump(nb, f, indent=2)

print(f"Notebook written → {nb_path}")
