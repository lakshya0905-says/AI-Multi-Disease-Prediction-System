"""
Doctor_Appointment.py — Professional appointment booking form.
No backend / database required. Validates and confirms the booking in-app.
"""

import os
import re
import streamlit as st
from datetime import date, time, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    with open(os.path.join(ROOT, "assets", "style.css")) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass

# ── Data ─────────────────────────────────────────────────────────────────────

DOCTORS = {
    "Dr. Aisha Patel — Endocrinologist (Diabetes)":           "Endocrinology",
    "Dr. Rajesh Kumar — Cardiologist (Heart Disease)":        "Cardiology",
    "Dr. Priya Sharma — Hepatologist (Liver Disease)":        "Hepatology",
    "Dr. Vikram Singh — Nephrologist (Kidney Disease)":       "Nephrology",
    "Dr. Meera Nair — General Physician":                     "General Medicine",
    "Dr. Arjun Mehta — Internal Medicine Specialist":         "Internal Medicine",
}

HOSPITALS = [
    "Apollo Hospitals, Mumbai",
    "Fortis Healthcare, Delhi",
    "AIIMS, New Delhi",
    "Manipal Hospital, Bangalore",
    "Narayana Health, Kolkata",
    "Medanta — The Medicity, Gurugram",
    "Kokilaben Dhirubhai Ambani Hospital, Mumbai",
    "Christian Medical College, Vellore",
]

TIMES = [
    "09:00 AM", "09:30 AM", "10:00 AM", "10:30 AM",
    "11:00 AM", "11:30 AM", "12:00 PM",
    "02:00 PM", "02:30 PM", "03:00 PM", "03:30 PM",
    "04:00 PM", "04:30 PM", "05:00 PM",
]

REASONS = [
    "Routine check-up",
    "Follow-up on recent diagnosis",
    "Diabetes management",
    "Heart health evaluation",
    "Liver function assessment",
    "Kidney health screening",
    "Blood test review",
    "Medication consultation",
    "Second opinion",
    "Other",
]

# ── Page ─────────────────────────────────────────────────────────────────────

st.markdown("# 👨‍⚕️ Doctor Appointment")
st.markdown("Book a consultation with one of our specialist doctors. Fill in your details below.")

# Success state
if st.session_state.get("appt_booked"):
    info = st.session_state["appt_info"]
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,#F0FDF4,#DCFCE7);
             border:2px solid #10B981;border-radius:16px;padding:2.5rem;text-align:center;">
            <div style="font-size:3rem;">✅</div>
            <h2 style="color:#065F46;margin:0.5rem 0;">Appointment Booked Successfully!</h2>
            <p style="color:#047857;font-size:1rem;margin:0 0 1.5rem;">
                Your appointment has been confirmed. You will receive a confirmation shortly.
            </p>
            <table style="margin:auto;border-collapse:collapse;text-align:left;font-size:0.92rem;">
                <tr><td style="padding:4px 16px;color:#6B7280;font-weight:500;">Patient</td>
                    <td style="padding:4px 16px;color:#111827;font-weight:600;">{info['name']}</td></tr>
                <tr><td style="padding:4px 16px;color:#6B7280;font-weight:500;">Doctor</td>
                    <td style="padding:4px 16px;color:#111827;font-weight:600;">{info['doctor']}</td></tr>
                <tr><td style="padding:4px 16px;color:#6B7280;font-weight:500;">Hospital</td>
                    <td style="padding:4px 16px;color:#111827;font-weight:600;">{info['hospital']}</td></tr>
                <tr><td style="padding:4px 16px;color:#6B7280;font-weight:500;">Date</td>
                    <td style="padding:4px 16px;color:#111827;font-weight:600;">{info['appt_date']}</td></tr>
                <tr><td style="padding:4px 16px;color:#6B7280;font-weight:500;">Time</td>
                    <td style="padding:4px 16px;color:#111827;font-weight:600;">{info['appt_time']}</td></tr>
                <tr><td style="padding:4px 16px;color:#6B7280;font-weight:500;">Reason</td>
                    <td style="padding:4px 16px;color:#111827;font-weight:600;">{info['reason']}</td></tr>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("📅 Book Another Appointment", type="primary"):
        st.session_state["appt_booked"] = False
        st.session_state.pop("appt_info", None)
        st.rerun()
    st.stop()

# ── Form ─────────────────────────────────────────────────────────────────────
st.divider()

with st.form("appointment_form"):
    st.markdown("### 👤 Patient Information")
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        name = st.text_input("Patient Name *", placeholder="Full name")
    with r1c2:
        age = st.number_input("Age *", min_value=1, max_value=120, value=30)
    with r1c3:
        gender = st.selectbox("Gender *", ["Male", "Female", "Other", "Prefer not to say"])

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        phone = st.text_input("Phone Number *", placeholder="+91 XXXXX XXXXX")
    with r2c2:
        email = st.text_input("Email Address *", placeholder="you@email.com")

    st.divider()
    st.markdown("### 🏥 Appointment Details")

    doctor   = st.selectbox("Select Doctor *", list(DOCTORS.keys()))
    hospital = st.selectbox("Select Hospital *", HOSPITALS)

    r3c1, r3c2 = st.columns(2)
    min_date = date.today() + timedelta(days=1)
    max_date = date.today() + timedelta(days=90)
    with r3c1:
        appt_date = st.date_input(
            "Appointment Date *",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
        )
    with r3c2:
        appt_time = st.selectbox("Appointment Time *", TIMES)

    reason = st.selectbox("Reason for Visit *", REASONS)
    notes  = st.text_area(
        "Additional Notes (optional)",
        placeholder="Any symptoms, recent test results, or other relevant information…",
        height=80,
    )

    st.divider()
    submitted = st.form_submit_button(
        "📅 Book Appointment",
        use_container_width=True,
        type="primary",
    )

# ── Validation & confirmation ─────────────────────────────────────────────────
if submitted:
    errors = []

    if not name.strip():
        errors.append("Patient name is required.")
    if not phone.strip():
        errors.append("Phone number is required.")
    if not re.match(r"^[\+0-9\s\-\(\)]{7,15}$", phone.strip()):
        errors.append("Phone number format appears invalid.")
    if not email.strip():
        errors.append("Email address is required.")
    if not re.match(r"^[\w\.\+\-]+@[\w\-]+\.[a-zA-Z]{2,}$", email.strip()):
        errors.append("Email address format appears invalid.")

    if errors:
        for e in errors:
            st.error(f"⚠️ {e}")
    else:
        st.session_state["appt_booked"] = True
        st.session_state["appt_info"] = {
            "name":       name.strip(),
            "age":        age,
            "gender":     gender,
            "phone":      phone.strip(),
            "email":      email.strip(),
            "doctor":     doctor,
            "hospital":   hospital,
            "appt_date":  appt_date.strftime("%A, %d %B %Y"),
            "appt_time":  appt_time,
            "reason":     reason,
            "notes":      notes.strip(),
        }
        st.rerun()

# ── Specialist info cards ─────────────────────────────────────────────────────
st.divider()
st.markdown("### 👨‍⚕️ Our Specialist Doctors")

doc_list = list(DOCTORS.items())
cols = st.columns(3)
icons = ["🩸", "❤️", "🫁", "🫘", "🩺", "🔬"]
for i, ((doc, specialty), icon) in enumerate(zip(doc_list, icons)):
    with cols[i % 3]:
        st.markdown(
            f"""
            <div class="metric-card blue" style="text-align:center;margin-bottom:1rem;">
                <div style="font-size:2rem;">{icon}</div>
                <div style="font-weight:600;color:#1E3A5F;font-size:0.9rem;">{doc}</div>
                <div style="color:#6B7280;font-size:0.78rem;">{specialty}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
