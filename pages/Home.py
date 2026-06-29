"""
Home.py — Landing page for the Multi Disease Prediction System.
"""

import streamlit as st

# ── CSS ──────────────────────────────────────────────────────────────────────
try:
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero-banner">
        <div style="font-size:3rem; margin-bottom:0.5rem;">🏥</div>
        <h1>AI-Powered Multi Disease Prediction System</h1>
        <p>
            Leveraging state-of-the-art Machine Learning to predict the risk of
            Diabetes, Heart Disease, Liver Disease and Kidney Disease —
            with SHAP explainability and personalised recommendations.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Disease cards ─────────────────────────────────────────────────────────────
st.markdown("## 🩺 Supported Diseases")

diseases = [
    {
        "icon": "🩸",
        "title": "Diabetes",
        "desc": "Predict diabetes risk using glucose, BMI, insulin levels and other metabolic markers.",
        "color": "#EFF6FF",
        "border": "#3B82F6",
    },
    {
        "icon": "❤️",
        "title": "Heart Disease",
        "desc": "Assess cardiovascular risk using chest pain type, cholesterol, ECG results and more.",
        "color": "#FFF1F2",
        "border": "#EF4444",
    },
    {
        "icon": "🫁",
        "title": "Liver Disease",
        "desc": "Detect liver disease via bilirubin, enzyme levels, protein ratios and patient demographics.",
        "color": "#FFFBEB",
        "border": "#F59E0B",
    },
    {
        "icon": "🫘",
        "title": "Kidney Disease",
        "desc": "Identify chronic kidney disease risk from blood counts, urine analysis and vitals.",
        "color": "#F0FDF4",
        "border": "#10B981",
    },
]

cols = st.columns(4, gap="medium")
for col, d in zip(cols, diseases):
    with col:
        st.markdown(
            f"""
            <div class="disease-card" style="background:{d['color']};
                 border-top:4px solid {d['border']};">
                <div style="font-size:2.5rem;">{d['icon']}</div>
                <h3 style="color:#1E3A5F; margin:0.5rem 0 0.3rem;">{d['title']}</h3>
                <p style="color:#6B7280; font-size:0.85rem; margin:0;">{d['desc']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ── Key statistics ─────────────────────────────────────────────────────────────
st.markdown("## 📊 System Performance at a Glance")

m1, m2, m3, m4, m5 = st.columns(5)
stats = [
    ("🩸", "Diabetes Accuracy",  "~77%",  "blue"),
    ("❤️", "Heart Accuracy",     "~88%",  "red"),
    ("🫁", "Liver Accuracy",     "~75%",  "orange"),
    ("🫘", "Kidney Accuracy",    "~98%",  "green"),
    ("🧬", "ML Models Trained",  "4",     "purple"),
]
for col, (icon, label, val, color) in zip([m1,m2,m3,m4,m5], stats):
    with col:
        st.markdown(
            f"""
            <div class="metric-card {color}" style="text-align:center;">
                <div style="font-size:1.8rem;">{icon}</div>
                <div style="font-size:1.6rem;font-weight:700;color:#1E3A5F;">{val}</div>
                <div style="color:#6B7280;font-size:0.78rem;">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ── Feature highlights ────────────────────────────────────────────────────────
st.markdown("## ✨ Key Features")

f1, f2, f3 = st.columns(3)
features = [
    (
        "🤖 Dynamic Predictions",
        "Features are detected automatically from each trained model pipeline. "
        "No hardcoded inputs — just upload a model and go.",
    ),
    (
        "🔍 SHAP Explainability",
        "Every prediction comes with a SHAP-powered explanation showing which "
        "features drove the result in plain English.",
    ),
    (
        "💊 Personalised Recommendations",
        "Receive lifestyle and clinical recommendations tailored to your predicted "
        "risk level and disease type.",
    ),
    (
        "📈 Model Performance Reports",
        "Explore confusion matrices, ROC curves, and feature importance charts "
        "generated during model training.",
    ),
    (
        "👨‍⚕️ Doctor Appointment Booking",
        "Book a consultation with a specialist directly from the app without "
        "leaving the dashboard.",
    ),
    (
        "🎨 Professional Medical UI",
        "Clean, responsive interface with colour-coded risk indicators and an "
        "intuitive navigation flow.",
    ),
]
for col, (title, body) in zip([f1, f2, f3, f1, f2, f3], features):
    with col:
        st.markdown(
            f"""
            <div class="metric-card blue" style="margin-bottom:1rem;">
                <h4 style="margin:0 0 0.4rem;color:#1E3A5F;">{title}</h4>
                <p style="color:#6B7280;font-size:0.85rem;margin:0;">{body}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

# ── How it works ──────────────────────────────────────────────────────────────
st.markdown("## 🔄 How It Works")

s1, s2, s3, s4 = st.columns(4)
steps = [
    ("1️⃣", "Select Disease", "Choose from Diabetes, Heart, Liver or Kidney prediction."),
    ("2️⃣", "Enter Details",   "Fill in the dynamically generated patient input form."),
    ("3️⃣", "Get Prediction",  "Receive an instant risk assessment with probability score."),
    ("4️⃣", "View Insights",   "Explore SHAP explanations and personalised recommendations."),
]
for col, (num, title, desc) in zip([s1,s2,s3,s4], steps):
    with col:
        st.markdown(
            f"""
            <div style="text-align:center;padding:1rem;background:#F8FAFF;
                 border-radius:12px;height:100%;">
                <div style="font-size:2rem;">{num}</div>
                <h4 style="color:#1E3A5F;margin:0.3rem 0;">{title}</h4>
                <p style="color:#6B7280;font-size:0.82rem;margin:0;">{desc}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.markdown(
    "<p style='text-align:center;color:#9CA3AF;font-size:0.8rem;'>"
    "⚕️ This system is intended for educational purposes only and does not "
    "constitute medical advice. Always consult a qualified healthcare professional.</p>",
    unsafe_allow_html=True,
)
