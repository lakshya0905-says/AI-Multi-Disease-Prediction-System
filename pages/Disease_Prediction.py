"""
Disease_Prediction.py — Dynamic prediction form backed by trained ML pipelines.
Features are auto-detected from each model; no hardcoding.
Includes: SHAP explainability, lifestyle inputs, and PDF report download.
"""

import sys
import os
import io
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ── path setup ───────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from utils.predict import load_pipeline, predict_single
from utils.shap_utils import explain_prediction

# PDF report (optional — degrades gracefully if reportlab missing)
try:
    from utils.pdf_report import generate_pdf_report
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

# ── CSS ──────────────────────────────────────────────────────────────────────
try:
    with open(os.path.join(ROOT, "assets", "style.css")) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ── helpers ──────────────────────────────────────────────────────────────────

DISEASE_META = {
    "Diabetes": {
        "key":   "diabetes",
        "icon":  "🩸",
        "color": "#3B82F6",
        "dataset": "datasets/diabetes.csv",
        "target":  "Outcome",
        "clean":   None,
    },
    "Heart Disease": {
        "key":   "heart",
        "icon":  "❤️",
        "color": "#EF4444",
        "dataset": "datasets/heart.csv",
        "target":  "target",
        "clean":   "heart",
    },
    "Liver Disease": {
        "key":   "liver",
        "icon":  "🫁",
        "color": "#F59E0B",
        "dataset": "datasets/liver.csv",
        "target":  "Dataset",
        "clean":   "liver",
    },
    "Kidney Disease": {
        "key":   "kidney",
        "icon":  "🫘",
        "color": "#10B981",
        "dataset": "datasets/kidney.csv",
        "target":  "classification",
        "clean":   "kidney",
    },
}

FEATURE_LABELS = {
    # Diabetes
    "Pregnancies":              "Pregnancies",
    "Glucose":                  "Glucose (mg/dL)",
    "BloodPressure":            "Blood Pressure (mm Hg)",
    "SkinThickness":            "Skin Thickness (mm)",
    "Insulin":                  "Insulin (μU/mL)",
    "BMI":                      "BMI",
    "DiabetesPedigreeFunction": "Diabetes Pedigree Function",
    "Age":                      "Age",
    # Heart
    "age":      "Age",
    "trestbps": "Resting Blood Pressure (mm Hg)",
    "chol":     "Serum Cholesterol (mg/dL)",
    "thalch":   "Max Heart Rate Achieved",
    "oldpeak":  "ST Depression (Oldpeak)",
    "ca":       "Number of Major Vessels (0-3)",
    "sex":      "Sex",
    "cp":       "Chest Pain Type",
    "fbs":      "Fasting Blood Sugar > 120 mg/dL",
    "restecg":  "Resting ECG Result",
    "exang":    "Exercise-Induced Angina",
    "slope":    "Slope of Peak Exercise ST",
    "thal":     "Thalassemia",
    # Liver
    "Total_Bilirubin":             "Total Bilirubin (mg/dL)",
    "Direct_Bilirubin":            "Direct Bilirubin (mg/dL)",
    "Alkaline_Phosphotase":        "Alkaline Phosphotase (IU/L)",
    "Alamine_Aminotransferase":    "Alamine Aminotransferase (IU/L)",
    "Aspartate_Aminotransferase":  "Aspartate Aminotransferase (IU/L)",
    "Total_Protiens":              "Total Proteins (g/dL)",
    "Albumin":                     "Albumin (g/dL)",
    "Albumin_and_Globulin_Ratio":  "Albumin & Globulin Ratio",
    "Gender":                      "Gender",
    # Kidney
    "bp":    "Blood Pressure (mm Hg)",
    "sg":    "Specific Gravity",
    "al":    "Albumin (0-5 scale)",
    "su":    "Sugar (0-5 scale)",
    "bgr":   "Blood Glucose Random (mg/dL)",
    "bu":    "Blood Urea (mg/dL)",
    "sc":    "Serum Creatinine (mg/dL)",
    "sod":   "Sodium (mEq/L)",
    "pot":   "Potassium (mEq/L)",
    "hemo":  "Hemoglobin (g/dL)",
    "pcv":   "Packed Cell Volume (%)",
    "wc":    "White Blood Cell Count (cells/μL)",
    "rc":    "Red Blood Cell Count (millions/μL)",
    "rbc":   "Red Blood Cells (urine)",
    "pc":    "Pus Cells (urine)",
    "pcc":   "Pus Cell Clumps",
    "ba":    "Bacteria",
    "htn":   "Hypertension",
    "dm":    "Diabetes Mellitus",
    "cad":   "Coronary Artery Disease",
    "appet": "Appetite",
    "pe":    "Pedal Edema",
    "ane":   "Anemia",
}

RECOMMENDATIONS = {
    "Diabetes": {
        1: [
            "🥗 Follow a low-glycaemic-index diet — limit refined sugars and white carbohydrates.",
            "🏃 Aim for at least 150 minutes of moderate aerobic exercise per week.",
            "⚖️ Target a healthy BMI (18.5–24.9) through sustainable lifestyle changes.",
            "🩺 Schedule regular HbA1c tests and fasting glucose checks.",
            "💊 Consult your doctor about metformin or other glucose-management therapies.",
            "🚭 Avoid smoking — it significantly worsens insulin resistance.",
        ],
        0: [
            "✅ Your results look healthy. Maintain your current lifestyle.",
            "🥦 Continue eating a balanced diet rich in vegetables, fibre and whole grains.",
            "🏋️ Keep up regular physical activity to preserve insulin sensitivity.",
            "📅 Screen annually if you have a family history of diabetes.",
        ],
    },
    "Heart Disease": {
        1: [
            "🫀 Consult a cardiologist as soon as possible for a full cardiac workup.",
            "🧂 Reduce sodium intake to lower blood pressure.",
            "🐟 Eat more omega-3-rich foods (salmon, flaxseed, walnuts).",
            "🚭 Stop smoking immediately — it doubles heart disease risk.",
            "💊 Discuss aspirin therapy and statins with your doctor.",
            "😴 Prioritise 7–9 hours of quality sleep per night.",
        ],
        0: [
            "✅ Low cardiac risk detected. Keep up the good work.",
            "🏃 Maintain regular cardiovascular exercise (walking, cycling, swimming).",
            "🥗 Stick to a Mediterranean-style diet.",
            "📏 Monitor your blood pressure and cholesterol annually.",
        ],
    },
    "Liver Disease": {
        1: [
            "🍺 Eliminate alcohol consumption immediately.",
            "🥗 Adopt a liver-friendly diet: leafy greens, garlic, turmeric, and antioxidants.",
            "💉 Get vaccinated against Hepatitis A and B if not already done.",
            "🩺 See a gastroenterologist or hepatologist for further evaluation.",
            "💊 Avoid self-medicating with herbal supplements — some are hepatotoxic.",
            "⚖️ Maintain a healthy weight to reduce the risk of fatty liver disease.",
        ],
        0: [
            "✅ Liver markers appear normal. Keep protecting your liver.",
            "🚫 Limit alcohol to no more than 14 units per week.",
            "💧 Stay well hydrated — aim for 2 litres of water daily.",
            "🌿 Eat plenty of fruits and vegetables to support liver detoxification.",
        ],
    },
    "Kidney Disease": {
        1: [
            "🩺 Consult a nephrologist urgently for comprehensive kidney function tests.",
            "💧 Stay well hydrated unless your doctor advises fluid restriction.",
            "🧂 Strictly limit sodium, potassium and phosphorus in your diet.",
            "💊 Review all medications — NSAIDs and contrast agents are nephrotoxic.",
            "📏 Control blood pressure rigorously (target < 130/80 mm Hg).",
            "🩸 Monitor eGFR, creatinine and urine albumin regularly.",
        ],
        0: [
            "✅ Kidney function indicators appear healthy.",
            "💧 Drink 2–3 litres of water daily to flush the kidneys.",
            "🧂 Keep salt intake low and avoid processed foods.",
            "📅 If diabetic or hypertensive, screen annually for CKD.",
        ],
    },
}


def clean_df(df: pd.DataFrame, disease_key: str) -> pd.DataFrame:
    """Apply the same cleaning steps as preprocessing.py."""
    if disease_key == "heart":
        df = df.drop(columns=["id", "dataset", "num"], errors="ignore")
        if "target" not in df.columns and "num" in df.columns:
            df["target"] = (df["num"] > 0).astype(int)
        for col in ["fbs", "exang"]:
            if col in df.columns:
                df[col] = df[col].map({"TRUE": 1, "FALSE": 0, True: 1, False: 0})
    elif disease_key == "liver":
        if "Dataset" in df.columns:
            df["Dataset"] = df["Dataset"].map({1: 1, 2: 0})
    elif disease_key == "kidney":
        df = df.drop(columns=["id"], errors="ignore")
        for col in df.select_dtypes("object").columns:
            df[col] = df[col].str.strip()
        df = df.replace(
            {"\tno": "no", "\tyes": "yes", "\tckd": "ckd", "ckd\t": "ckd", " ckd": "ckd"}
        )
        for col in ["pcv", "wc", "rc"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        if "classification" in df.columns:
            df["classification"] = df["classification"].map({"ckd": 1, "notckd": 0})
    return df


@st.cache_resource(show_spinner=False)
def get_pipeline(disease_key: str):
    return load_pipeline(disease_key, models_dir=os.path.join(ROOT, "models"))


@st.cache_data(show_spinner=False)
def get_feature_schema(disease_key: str, dataset: str, target: str):
    """Return (num_cols, cat_cols, cat_options, num_stats) for building the form."""
    df = pd.read_csv(os.path.join(ROOT, dataset))
    df = clean_df(df, disease_key)
    X  = df.drop(columns=[target], errors="ignore")
    X  = X.dropna(how="all")

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    cat_options = {}
    for col in cat_cols:
        vals = sorted(X[col].dropna().unique().tolist(), key=str)
        cat_options[col] = vals

    num_stats = {}
    for col in num_cols:
        s = X[col].dropna()
        num_stats[col] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "mean": float(s.mean()),
            "std": float(s.std()),
        }

    return num_cols, cat_cols, cat_options, num_stats


def build_shap_bar_inline(pipeline, input_dict: dict, feature_names: list):
    """Generate a quick SHAP waterfall / bar for a single prediction."""
    try:
        import shap
        preprocessor = pipeline.named_steps["preprocessor"]
        model        = pipeline.named_steps["model"]
        df_in        = pd.DataFrame([input_dict])
        X_t          = preprocessor.transform(df_in)

        try:
            explainer   = shap.TreeExplainer(model)
            shap_vals   = explainer.shap_values(X_t)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
        except Exception:
            bg   = shap.sample(X_t, min(10, X_t.shape[0]))
            expl = shap.KernelExplainer(model.predict_proba, bg)
            shap_vals = expl.shap_values(X_t)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]

        num_cols = df_in.select_dtypes(include="number").columns.tolist()
        cat_cols = df_in.select_dtypes(include=["object", "category"]).columns.tolist()
        trans_names = list(num_cols)
        if cat_cols and "cat" in preprocessor.named_transformers_:
            ohe = preprocessor.named_transformers_["cat"]["encoder"]
            trans_names += list(ohe.get_feature_names_out(cat_cols))

        sv = shap_vals[0] if shap_vals.ndim > 1 else shap_vals
        n = min(len(sv), len(trans_names))
        sv, trans_names = sv[:n], trans_names[:n]

        idx = np.argsort(np.abs(sv))[::-1][:12]
        top_names = [trans_names[i] for i in idx]
        top_vals  = sv[idx]

        colors_list = ["#EF4444" if v > 0 else "#10B981" for v in top_vals]

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(top_names[::-1], top_vals[::-1], color=colors_list[::-1])
        ax.axvline(0, color="#374151", linewidth=0.8, linestyle="--")
        ax.set_xlabel("SHAP value (impact on model output)", fontsize=9)
        ax.set_title("Feature Impact on This Prediction", fontsize=10, fontweight="bold")
        ax.tick_params(labelsize=8)
        fig.patch.set_facecolor("#F9FAFB")
        ax.set_facecolor("#F9FAFB")
        plt.tight_layout()
        return fig, {trans_names[i]: float(sv[i]) for i in range(n)}
    except Exception:
        return None, {}


# ── Page ──────────────────────────────────────────────────────────────────────

st.markdown("# 🩺 Disease Prediction")
st.markdown("Select a disease, fill in the patient details and lifestyle habits, then get an instant AI-powered risk assessment with a downloadable PDF report.")

disease_name = st.selectbox(
    "Select Disease",
    list(DISEASE_META.keys()),
    format_func=lambda x: f"{DISEASE_META[x]['icon']}  {x}",
)

meta = DISEASE_META[disease_name]
disease_key = meta["key"]

with st.spinner("Loading model…"):
    pipeline = get_pipeline(disease_key)

with st.spinner("Detecting features…"):
    num_cols, cat_cols, cat_options, num_stats = get_feature_schema(
        disease_key, meta["dataset"], meta["target"]
    )

st.divider()

# ── Patient info & lifestyle (always shown) ───────────────────────────────────
st.markdown("### 👤 Patient Information & Lifestyle Habits")
st.caption("This information is included in the PDF report and used for personalised recommendations.")

pi_col1, pi_col2, pi_col3 = st.columns(3)
with pi_col1:
    patient_name = st.text_input("Patient Name (optional)", placeholder="Full name")
with pi_col2:
    patient_age = st.number_input("Patient Age (optional)", min_value=0, max_value=120, value=0,
                                   help="0 = not provided")
with pi_col3:
    patient_gender = st.selectbox("Gender (optional)",
                                   ["Not specified", "Male", "Female", "Other"])

lc1, lc2, lc3, lc4 = st.columns(4)
with lc1:
    smoking = st.selectbox("🚭 Smoking Status",
                            ["Not specified", "Never smoked", "Former smoker",
                             "Occasional smoker", "Regular smoker"])
with lc2:
    exercise = st.selectbox("🏃 Exercise Frequency",
                             ["Not specified", "Sedentary (none)",
                              "Light (1-2x/week)", "Moderate (3-4x/week)",
                              "Active (5+x/week)"])
with lc3:
    alcohol = st.selectbox("🍺 Alcohol Consumption",
                            ["Not specified", "None", "Occasional (social)",
                             "Moderate (weekly)", "Heavy (daily)"])
with lc4:
    diet = st.selectbox("🥗 Diet Quality",
                         ["Not specified", "Poor (processed foods)",
                          "Fair (mixed diet)", "Good (balanced)",
                          "Excellent (plant-rich)"])

st.divider()
st.markdown(
    f"<h3 style='color:{meta['color']};'>{meta['icon']} {disease_name} — Clinical Input Form</h3>",
    unsafe_allow_html=True,
)

# ── Dynamic clinical form ───────────────────────────────────────────────────
input_dict: dict = {}

with st.form(key="prediction_form"):
    all_cols = num_cols + cat_cols
    n_cols   = 3
    rows     = [all_cols[i : i + n_cols] for i in range(0, len(all_cols), n_cols)]

    for row in rows:
        cols_ui = st.columns(len(row))
        for ui_col, feature in zip(cols_ui, row):
            label = FEATURE_LABELS.get(feature, feature)
            with ui_col:
                if feature in cat_cols:
                    opts = cat_options[feature]
                    display = [str(o) for o in opts]
                    choice  = st.selectbox(label, display, key=f"inp_{feature}")
                    try:
                        if opts and isinstance(opts[0], bool):
                            input_dict[feature] = choice == "True"
                        else:
                            input_dict[feature] = choice
                    except Exception:
                        input_dict[feature] = choice
                else:
                    s = num_stats[feature]
                    step = round((s["max"] - s["min"]) / 200, 4)
                    step = max(step, 0.01)
                    val  = st.number_input(
                        label,
                        min_value=float(s["min"]),
                        max_value=float(s["max"]),
                        value=float(round(s["mean"], 2)),
                        step=step,
                        key=f"inp_{feature}",
                    )
                    input_dict[feature] = val

    submitted = st.form_submit_button(
        f"🔍 Predict {disease_name} Risk",
        use_container_width=True,
        type="primary",
    )

# ── Prediction output ─────────────────────────────────────────────────────────
if submitted:
    with st.spinner("Running prediction…"):
        result = predict_single(pipeline, input_dict)

    pred  = result["prediction"]
    prob  = result["probability"]
    label = result["label"]

    # Risk tier
    if prob >= 0.65:
        tier, tier_class, tier_icon = "High Risk",    "result-positive", "🔴"
    elif prob >= 0.40:
        tier, tier_class, tier_icon = "Medium Risk",  "result-medium",   "🟡"
    else:
        tier, tier_class, tier_icon = "Low Risk",     "result-negative", "🟢"

    st.divider()
    st.markdown("## 📋 Prediction Results")

    res_col, prob_col = st.columns([1, 1])
    with res_col:
        st.markdown(
            f"""
            <div class="{tier_class}">
                <div style="font-size:2.5rem;">{tier_icon}</div>
                <h2 style="margin:0.3rem 0;">{tier}</h2>
                <p style="font-size:1rem;margin:0;">{label}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with prob_col:
        st.markdown("#### Risk Probability")
        st.progress(prob)
        c1, c2, c3 = st.columns(3)
        c1.metric("Probability", f"{prob*100:.1f}%")
        c2.metric("Prediction",  "Positive" if pred == 1 else "Negative")
        c3.metric("Confidence",  f"{max(prob, 1-prob)*100:.1f}%")

    st.divider()

    # ── SHAP explanation ──────────────────────────────────────────────────────
    st.markdown("### 🔍 SHAP Feature Importance")
    with st.spinner("Computing SHAP values…"):
        fig, shap_dict = build_shap_bar_inline(pipeline, input_dict, num_cols + cat_cols)

    if fig:
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        if shap_dict:
            st.markdown("**Top feature impacts (positive = increases risk, negative = decreases risk):**")
            top5 = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:5]
            for feat, val in top5:
                direction = "⬆️ increases" if val > 0 else "⬇️ decreases"
                st.markdown(f"- **{feat}**: {direction} predicted risk (SHAP = `{val:+.4f}`)")
    else:
        st.info("SHAP plot could not be generated for this model type.")

    # Plain-English explanation
    st.markdown("### 📝 Plain-English Explanation")
    with st.expander("View detailed explanation", expanded=True):
        if shap_dict:
            feat_importance = {k: abs(v) for k, v in shap_dict.items()}
        else:
            feat_importance = {f: 1.0 for f in (num_cols + cat_cols)[:5]}

        explanation = explain_prediction(pipeline, input_dict, feat_importance, disease_key)
        st.code(explanation, language=None)

    st.divider()

    # ── Recommendations ───────────────────────────────────────────────────────
    st.markdown("### 💊 Lifestyle Recommendations")
    recs = RECOMMENDATIONS.get(disease_name, {}).get(pred, [])
    if recs:
        rec_html = "".join(f"<li style='margin:0.4rem 0;'>{r}</li>" for r in recs)
        st.markdown(
            f"""
            <div class="rec-box">
                <ul style="margin:0; padding-left:1.2rem;">{rec_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ── PDF Download ──────────────────────────────────────────────────────────
    st.markdown("### 📄 Download Health Report")

    if PDF_AVAILABLE:
        try:
            patient_info = {
                "name":     patient_name.strip() or "Not provided",
                "age":      patient_age if patient_age > 0 else "Not provided",
                "gender":   patient_gender if patient_gender != "Not specified" else "Not provided",
                "smoking":  smoking  if smoking  != "Not specified" else "",
                "exercise": exercise if exercise != "Not specified" else "",
                "alcohol":  alcohol  if alcohol  != "Not specified" else "",
                "diet":     diet     if diet     != "Not specified" else "",
            }

            with st.spinner("Generating PDF report…"):
                pdf_bytes = generate_pdf_report(
                    disease_name   = disease_name,
                    prediction     = pred,
                    probability    = prob,
                    input_dict     = input_dict,
                    shap_dict      = shap_dict,
                    recommendations= recs,
                    patient_info   = patient_info,
                )

            from datetime import datetime
            filename = (
                f"health_report_{disease_key}_"
                f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            )

            st.download_button(
                label     = "📥 Download PDF Health Report",
                data      = pdf_bytes,
                file_name = filename,
                mime      = "application/pdf",
                use_container_width=True,
                type      = "primary",
            )
            st.caption(
                "The PDF includes your risk score, input values, SHAP feature impacts, "
                "personalised recommendations, and a medical disclaimer."
            )

        except Exception as e:
            st.warning(f"PDF generation failed: {e}")
    else:
        st.info(
            "📦 PDF report generation requires **reportlab**. "
            "Install it with `pip install reportlab` and restart the app."
        )

    st.markdown(
        "<p style='color:#9CA3AF;font-size:0.78rem;margin-top:1rem;'>"
        "⚕️ This prediction is generated by a machine learning model for educational "
        "purposes only. It is not a medical diagnosis. Please consult a qualified "
        "healthcare professional for clinical advice.</p>",
        unsafe_allow_html=True,
    )
