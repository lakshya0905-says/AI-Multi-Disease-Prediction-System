"""
app.py — Entry point for the AI-Powered Multi Disease Prediction System.
Run with: streamlit run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="AI Multi Disease Prediction System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── shared CSS ──────────────────────────────────────────────────────────────
def load_css():
    with open("assets/style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

try:
    load_css()
except FileNotFoundError:
    pass

# ── sidebar nav ─────────────────────────────────────────────────────────────
st.sidebar.markdown(
    """
    <div style='text-align:center; padding: 1rem 0;'>
        <span style='font-size:2.5rem;'>🏥</span>
        <h2 style='margin:0; color:#1E3A5F; font-size:1.1rem; font-weight:700;'>
            AI Disease Prediction
        </h2>
        <p style='color:#6B7280; font-size:0.75rem; margin:0;'>Powered by Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.divider()

pages = {
    "🏠 Home":               "pages/Home.py",
    "🩺 Disease Prediction": "pages/Disease_Prediction.py",
    "📊 Model Performance":  "pages/Model_Performance.py",
    "👨‍⚕️ Doctor Appointment": "pages/Doctor_Appointment.py",
    "ℹ️ About":               "pages/About.py",
}

# Redirect to Home by default
pg = st.navigation(
    [
        st.Page("pages/Home.py",               title="Home",               icon="🏠"),
        st.Page("pages/Disease_Prediction.py", title="Disease Prediction", icon="🩺"),
        st.Page("pages/Model_Performance.py",  title="Model Performance",  icon="📊"),
        st.Page("pages/Doctor_Appointment.py", title="Doctor Appointment", icon="👨‍⚕️"),
        st.Page("pages/About.py",              title="About",              icon="ℹ️"),
    ]
)

st.sidebar.divider()
st.sidebar.markdown(
    "<p style='text-align:center;color:#9CA3AF;font-size:0.72rem;'>"
    "© 2025 AI Disease Prediction System</p>",
    unsafe_allow_html=True,
)

pg.run()
