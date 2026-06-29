"""
Model_Performance.py — Display pre-generated evaluation plots from outputs/.
No model retraining. All images are loaded from disk.
"""

import os
import streamlit as st
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS = os.path.join(ROOT, "outputs")

try:
    with open(os.path.join(ROOT, "assets", "style.css")) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ── helpers ──────────────────────────────────────────────────────────────────

def img(name: str):
    path = os.path.join(OUTPUTS, name)
    if os.path.exists(path):
        return Image.open(path)
    return None

def show_img(name: str, caption: str = ""):
    i = img(name)
    if i:
        st.image(i, caption=caption, use_container_width=True)
    else:
        st.warning(f"Image not found: {name}")

# ── Page ──────────────────────────────────────────────────────────────────────

st.markdown("# 📊 Model Performance")
st.markdown(
    "Evaluation plots generated during model training are displayed below. "
    "Use the tabs to explore each disease's results."
)

tab1, tab2, tab3, tab4 = st.tabs(["🩸 Diabetes", "❤️ Heart Disease", "🫁 Liver Disease", "🫘 Kidney Disease"])

# ─────────────────────── DIABETES ────────────────────────────────────────────
with tab1:
    st.markdown("## 🩸 Diabetes Model Performance")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Confusion Matrix")
        show_img("diabetes_confusion_matrix.png")
    with c2:
        st.markdown("### ROC Curve")
        show_img("diabetes_roc_curve.png")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### Feature Importance")
        show_img("diabetes_feature_importance.png")
    with c4:
        st.markdown("### Model Comparison")
        show_img("diabetes_model_comparison.png")

    st.markdown("### Exploratory Visualisations")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown("#### Target Distribution")
        show_img("diabetes_target_dist.png")
    with e2:
        st.markdown("#### Box Plots")
        show_img("diabetes_boxplots.png")
    with e3:
        st.markdown("#### Histograms")
        show_img("diabetes_histograms.png")

    st.markdown("#### Correlation Heatmap")
    show_img("diabetes_heatmap.png")

# ─────────────────────── HEART ───────────────────────────────────────────────
with tab2:
    st.markdown("## ❤️ Heart Disease Model Performance")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Confusion Matrix")
        show_img("heart_confusion_matrix.png")
    with c2:
        st.markdown("### ROC Curve")
        show_img("heart_roc_curve.png")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### Feature Importance")
        show_img("heart_feature_importance.png")
    with c4:
        st.markdown("### Model Comparison")
        show_img("heart_model_comparison.png")

    st.markdown("### Exploratory Visualisations")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("#### Target Distribution")
        show_img("heart_target_dist.png")
    with e2:
        st.markdown("#### Box Plots")
        show_img("heart_boxplots.png")

    st.markdown("#### Histograms")
    show_img("heart_histograms.png")

    st.markdown("#### Categorical Distributions")
    cat_imgs = [
        ("heart_count_sex.png",     "Sex"),
        ("heart_count_cp.png",      "Chest Pain Type"),
        ("heart_count_restecg.png", "Resting ECG"),
        ("heart_count_slope.png",   "Slope"),
    ]
    cols = st.columns(4)
    for col, (fname, label) in zip(cols, cat_imgs):
        with col:
            st.markdown(f"**{label}**")
            show_img(fname)

    st.markdown("#### Correlation Heatmap")
    show_img("heart_heatmap.png")

# ─────────────────────── LIVER ───────────────────────────────────────────────
with tab3:
    st.markdown("## 🫁 Liver Disease Model Performance")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Confusion Matrix")
        show_img("liver_confusion_matrix.png")
    with c2:
        st.markdown("### ROC Curve")
        show_img("liver_roc_curve.png")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### Feature Importance")
        show_img("liver_feature_importance.png")
    with c4:
        st.markdown("### Model Comparison")
        show_img("liver_model_comparison.png")

    st.markdown("### Exploratory Visualisations")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown("#### Target Distribution")
        show_img("liver_target_dist.png")
    with e2:
        st.markdown("#### Gender Distribution")
        show_img("liver_count_Gender.png")
    with e3:
        st.markdown("#### Box Plots")
        show_img("liver_boxplots.png")

    st.markdown("#### Histograms")
    show_img("liver_histograms.png")

    st.markdown("#### Correlation Heatmap")
    show_img("liver_heatmap.png")

# ─────────────────────── KIDNEY ──────────────────────────────────────────────
with tab4:
    st.markdown("## 🫘 Kidney Disease Model Performance")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Confusion Matrix")
        show_img("kidney_confusion_matrix.png")
    with c2:
        st.markdown("### ROC Curve")
        show_img("kidney_roc_curve.png")

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### Feature Importance")
        show_img("kidney_feature_importance.png")
    with c4:
        st.markdown("### Model Comparison")
        show_img("kidney_model_comparison.png")

    st.markdown("### Exploratory Visualisations")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("#### Target Distribution")
        show_img("kidney_target_dist.png")
    with e2:
        st.markdown("#### Box Plots")
        show_img("kidney_boxplots.png")

    st.markdown("#### Histograms")
    show_img("kidney_histograms.png")

    st.markdown("#### Categorical Distributions")
    kidney_cats = [
        ("kidney_count_rbc.png", "Red Blood Cells"),
        ("kidney_count_pc.png",  "Pus Cells"),
        ("kidney_count_pcc.png", "Pus Cell Clumps"),
        ("kidney_count_ba.png",  "Bacteria"),
    ]
    cols = st.columns(4)
    for col, (fname, label) in zip(cols, kidney_cats):
        with col:
            st.markdown(f"**{label}**")
            show_img(fname)

    st.markdown("#### Correlation Heatmap")
    show_img("kidney_heatmap.png")
