"""
About.py — Project overview, tech stack, ML algorithms, team and future scope.
"""

import os
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    with open(os.path.join(ROOT, "assets", "style.css")) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <div style="font-size:3rem;">🧬</div>
        <h1>About This Project</h1>
        <p>
            An AI-powered clinical decision-support system that predicts the risk of
            four major diseases using state-of-the-art Machine Learning — with
            transparency, explainability, and actionable insights built in.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Project overview ──────────────────────────────────────────────────────────
st.markdown("## 📖 Project Overview")
st.markdown(
    """
    The **AI-Powered Multi Disease Prediction System (MDPS)** is a full-stack
    data-science project that combines rigorous ML modelling with a professional
    Streamlit web application.

    The system covers four critical diseases that together account for a significant
    share of global morbidity:

    | Disease | Dataset | Key Risk Factors |
    |---------|---------|-----------------|
    | 🩸 Diabetes | Pima Indian Diabetes (NIDDK) | Glucose, BMI, Insulin, Pregnancies |
    | ❤️ Heart Disease | UCI Heart Disease (multi-centre) | Chest pain, Cholesterol, ECG |
    | 🫁 Liver Disease | Indian Liver Patient Dataset | Bilirubin, Enzymes, Protein ratio |
    | 🫘 Kidney Disease | UCI Chronic Kidney Disease | Creatinine, Haemoglobin, Urine analysis |

    Every prediction is backed by **SHAP explainability** so clinicians and patients
    can understand *why* the model reached a conclusion, not just *what* it concluded.
    """
)

st.divider()

# ── Technologies ──────────────────────────────────────────────────────────────
st.markdown("## 🛠️ Technologies Used")

tech_rows = [
    [
        ("🐍", "Python 3.10+",      "Core programming language"),
        ("🤖", "scikit-learn",      "ML pipelines, preprocessing, evaluation"),
        ("🌲", "SHAP",              "Model explainability (TreeExplainer / KernelExplainer)"),
        ("📊", "Pandas & NumPy",    "Data manipulation and numerical computing"),
    ],
    [
        ("📈", "Matplotlib / Seaborn", "Training-time evaluation plots"),
        ("🌐", "Streamlit",            "Interactive web application framework"),
        ("💾", "Joblib",               "Model serialisation (.pkl pipelines)"),
        ("🔬", "Plotly",               "Interactive charting"),
    ],
]

for row in tech_rows:
    cols = st.columns(4)
    for col, (icon, name, desc) in zip(cols, row):
        with col:
            st.markdown(
                f"""
                <div class="metric-card blue" style="text-align:center;">
                    <div style="font-size:1.8rem;">{icon}</div>
                    <div style="font-weight:700;color:#1E3A5F;">{name}</div>
                    <div style="color:#6B7280;font-size:0.78rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()

# ── ML Algorithms ─────────────────────────────────────────────────────────────
st.markdown("## 🧠 Machine Learning Algorithms")

algos = [
    ("🌲", "Random Forest",       "Ensemble of decision trees with bagging. Robust to outliers and overfitting. Used as primary model for Kidney and Liver disease."),
    ("⚡", "Gradient Boosting",    "Sequential ensemble that corrects errors iteratively (XGBoost / GBM). Achieves high accuracy on tabular data."),
    ("📏", "Logistic Regression",  "Linear baseline model with probabilistic output. Interpretable and fast. Used for benchmarking."),
    ("🔵", "Support Vector Machine","Margin-maximising classifier effective in high-dimensional spaces. Evaluated as part of model selection."),
    ("🌿", "Decision Tree",        "Single tree model used for interpretability comparison and as a component in ensemble methods."),
    ("🔢", "K-Nearest Neighbours", "Instance-based learner. Included in model comparison experiments."),
]

for icon, name, desc in algos:
    st.markdown(
        f"""
        <div class="metric-card blue" style="display:flex;align-items:flex-start;gap:1rem;margin-bottom:0.6rem;">
            <span style="font-size:1.6rem;">{icon}</span>
            <div>
                <strong style="color:#1E3A5F;">{name}</strong>
                <p style="color:#6B7280;font-size:0.85rem;margin:0.2rem 0 0;">{desc}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ── Pipeline architecture ─────────────────────────────────────────────────────
st.markdown("## 🏗️ ML Pipeline Architecture")
st.markdown(
    """
    Each disease model is packaged as a **scikit-learn `Pipeline`** object
    containing two named steps:

    ```
    Pipeline(steps=[
        ('preprocessor', ColumnTransformer([
            ('num', Pipeline([SimpleImputer(median) → StandardScaler]), numeric_cols),
            ('cat', Pipeline([SimpleImputer(mode)   → OneHotEncoder]),  categorical_cols),
        ])),
        ('model', <BestClassifier>)
    ])
    ```

    This design ensures:
    - **No data leakage** — the scaler is fit only on training data.
    - **Reproducibility** — the full transform+predict chain is saved in one `.pkl`.
    - **Dynamic feature detection** — the Streamlit app introspects the pipeline at
      runtime to build input forms automatically.
    """
)

st.divider()

# ── Developers ───────────────────────────────────────────────────────────────
st.markdown("## 👥 Development Team")

devs = [
    ("👩‍💻", "ML Engineer",       "Designed training pipelines, feature engineering, model selection and SHAP integration."),
    ("🎨", "UI/UX Designer",      "Built the Streamlit frontend, CSS theming and responsive layout."),
    ("📊", "Data Analyst",        "Conducted exploratory data analysis, visualisations and statistical validation."),
    ("⚕️", "Domain Consultant",   "Provided clinical guidance on feature interpretation and recommendation logic."),
]

cols = st.columns(4)
for col, (icon, role, desc) in zip(cols, devs):
    with col:
        st.markdown(
            f"""
            <div class="disease-card" style="background:#F8FAFF;border-top:4px solid #3B82F6;">
                <div style="font-size:2.5rem;">{icon}</div>
                <h4 style="color:#1E3A5F;margin:0.4rem 0;">{role}</h4>
                <p style="color:#6B7280;font-size:0.8rem;margin:0;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ── Future scope ──────────────────────────────────────────────────────────────
st.markdown("## 🚀 Future Scope")

future = [
    ("🔬", "Additional Diseases",    "Extend to Parkinson's, Alzheimer's, Pneumonia, and Cancer screening."),
    ("📱", "Mobile Application",     "React Native / Flutter app for on-the-go health risk assessment."),
    ("🏥", "EHR Integration",        "Connect to Electronic Health Records for automatic feature pre-fill."),
    ("🤖", "LLM-Powered Reports",    "Generate detailed clinical narrative reports using large language models."),
    ("📡", "Real-time Monitoring",   "Wearable device integration for continuous risk tracking."),
    ("🌍", "Multi-language Support", "Localisation for regional languages to improve healthcare accessibility."),
    ("☁️", "Cloud Deployment",       "Production deployment on AWS / GCP with authentication and audit logs."),
    ("🔐", "HIPAA Compliance",       "End-to-end encryption and regulatory compliance for clinical settings."),
]

rows = [future[:4], future[4:]]
for row in rows:
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, row):
        with col:
            st.markdown(
                f"""
                <div class="metric-card purple" style="text-align:center;margin-bottom:0.8rem;">
                    <div style="font-size:1.6rem;">{icon}</div>
                    <div style="font-weight:600;color:#1E3A5F;font-size:0.88rem;">{title}</div>
                    <div style="color:#6B7280;font-size:0.76rem;">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.divider()
st.markdown(
    """
    <p style='text-align:center;color:#9CA3AF;font-size:0.8rem;'>
        ⚕️ This system is intended for educational and research purposes only.<br>
        It does not constitute medical advice or replace professional clinical assessment.<br>
        Always consult a qualified healthcare professional for diagnosis and treatment.
    </p>
    """,
    unsafe_allow_html=True,
)
