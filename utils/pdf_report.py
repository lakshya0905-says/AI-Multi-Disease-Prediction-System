"""
pdf_report.py — Generate a downloadable PDF health summary after prediction.
Uses reportlab for rich multi-section PDF output.
"""

from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# reportlab imports (graceful fallback if missing)
# ---------------------------------------------------------------------------
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        HRFlowable,
    )
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

COLOR_BLUE   = colors.HexColor("#1E3A5F")
COLOR_LIGHT  = colors.HexColor("#EFF6FF")
COLOR_RED    = colors.HexColor("#EF4444")
COLOR_GREEN  = colors.HexColor("#10B981")
COLOR_ORANGE = colors.HexColor("#F59E0B")
COLOR_GREY   = colors.HexColor("#6B7280")
COLOR_WHITE  = colors.white
COLOR_BG     = colors.HexColor("#F9FAFB")


def _risk_color(prob: float):
    if prob >= 0.65:
        return COLOR_RED
    elif prob >= 0.40:
        return COLOR_ORANGE
    return COLOR_GREEN


def _risk_label(prob: float) -> str:
    if prob >= 0.65:
        return "HIGH RISK"
    elif prob >= 0.40:
        return "MODERATE RISK"
    return "LOW RISK"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_pdf_report(
    disease_name: str,
    prediction: int,
    probability: float,
    input_dict: dict,
    shap_dict: dict,
    recommendations: list[str],
    patient_info: Optional[dict] = None,
) -> bytes:
    """
    Build and return a PDF health summary as raw bytes.

    Parameters
    ----------
    disease_name    : e.g. "Diabetes"
    prediction      : 0 or 1
    probability     : float 0-1
    input_dict      : feature name → value (the form inputs)
    shap_dict       : feature name → SHAP value (can be empty)
    recommendations : list of recommendation strings
    patient_info    : optional dict with keys name, age, gender (lifestyle extras)

    Returns
    -------
    bytes — ready to pass to st.download_button
    """
    if not REPORTLAB_AVAILABLE:
        raise ImportError(
            "reportlab is required for PDF generation. "
            "Install it with:  pip install reportlab"
        )

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title=f"{disease_name} Health Report",
        author="AI Multi-Disease Prediction System",
    )

    styles = getSampleStyleSheet()
    story  = []

    # ── Helper styles ───────────────────────────────────────────────────────
    h1 = ParagraphStyle("h1", parent=styles["Heading1"],
                        fontSize=20, textColor=COLOR_BLUE,
                        spaceAfter=6, alignment=TA_CENTER)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"],
                        fontSize=14, textColor=COLOR_BLUE,
                        spaceBefore=14, spaceAfter=4)
    body = ParagraphStyle("body", parent=styles["Normal"],
                          fontSize=10, textColor=colors.black,
                          spaceAfter=4, leading=14)
    small = ParagraphStyle("small", parent=styles["Normal"],
                           fontSize=8, textColor=COLOR_GREY,
                           spaceAfter=2, leading=11)
    centre = ParagraphStyle("centre", parent=styles["Normal"],
                            fontSize=10, alignment=TA_CENTER)

    # ── Header banner ───────────────────────────────────────────────────────
    story.append(Paragraph("🏥 AI Multi-Disease Prediction System", h1))
    story.append(Paragraph(f"Health Risk Summary Report — {disease_name}", h1))

    report_date = datetime.now().strftime("%d %B %Y, %H:%M")
    story.append(Paragraph(f"Generated: {report_date}", small))
    story.append(HRFlowable(width="100%", thickness=2, color=COLOR_BLUE))
    story.append(Spacer(1, 0.4 * cm))

    # ── Patient info (if provided) ──────────────────────────────────────────
    if patient_info:
        story.append(Paragraph("Patient Information", h2))
        pi_data = [
            ["Field", "Value"],
            ["Name",   patient_info.get("name",   "Not provided")],
            ["Age",    str(patient_info.get("age",    "—"))],
            ["Gender", patient_info.get("gender", "Not provided")],
        ]
        # Add lifestyle keys if present
        lifestyle_keys = ["smoking", "exercise", "alcohol", "diet"]
        labels = {
            "smoking":  "Smoking Status",
            "exercise": "Exercise Frequency",
            "alcohol":  "Alcohol Consumption",
            "diet":     "Diet Quality",
        }
        for k in lifestyle_keys:
            if k in patient_info and patient_info[k]:
                pi_data.append([labels[k], str(patient_info[k])])

        pi_table = Table(pi_data, colWidths=[5 * cm, 12 * cm])
        pi_table.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0), COLOR_BLUE),
            ("TEXTCOLOR",   (0, 0), (-1, 0), COLOR_WHITE),
            ("FONTNAME",    (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",    (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLOR_BG, COLOR_WHITE]),
            ("GRID",        (0, 0), (-1, -1), 0.5, colors.lightgrey),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",(0, 0), (-1, -1), 6),
            ("TOPPADDING",  (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 4),
        ]))
        story.append(pi_table)
        story.append(Spacer(1, 0.4 * cm))

    # ── Risk result banner ──────────────────────────────────────────────────
    story.append(Paragraph("Prediction Result", h2))

    risk_lbl   = _risk_label(probability)
    risk_col   = _risk_color(probability)
    result_lbl = "POSITIVE — Disease Indicated" if prediction == 1 else "NEGATIVE — No Disease Indicated"
    pct        = f"{probability * 100:.1f}%"
    confidence = f"{max(probability, 1 - probability) * 100:.1f}%"

    result_data = [
        ["Risk Level", "Outcome", "Probability", "Confidence"],
        [risk_lbl,     result_lbl, pct,           confidence],
    ]
    result_table = Table(result_data, colWidths=[4 * cm, 6 * cm, 3.5 * cm, 3.5 * cm])
    result_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), COLOR_BLUE),
        ("TEXTCOLOR",    (0, 0), (-1, 0), COLOR_WHITE),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 10),
        ("BACKGROUND",   (0, 1), (0, 1), risk_col),
        ("TEXTCOLOR",    (0, 1), (0, 1), COLOR_WHITE),
        ("FONTNAME",     (0, 1), (-1, 1), "Helvetica-Bold"),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("GRID",         (0, 0), (-1, -1), 0.5, colors.lightgrey),
        ("TOPPADDING",   (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 8),
    ]))
    story.append(result_table)
    story.append(Spacer(1, 0.4 * cm))

    # ── Input values used ───────────────────────────────────────────────────
    story.append(Paragraph("Input Values Used for Prediction", h2))
    story.append(Paragraph(
        "The following clinical and lifestyle values were entered and used by the ML model:",
        body,
    ))

    rows   = list(input_dict.items())
    n_rows = len(rows)
    # 2-column layout
    paired = []
    for i in range(0, n_rows, 2):
        left  = rows[i]
        right = rows[i + 1] if i + 1 < n_rows else ("", "")
        paired.append([left[0], str(left[1]), right[0], str(right[1])])

    hdr_row   = [["Parameter", "Value", "Parameter", "Value"]]
    table_data = hdr_row + paired
    inp_table  = Table(table_data, colWidths=[5.5 * cm, 3 * cm, 5.5 * cm, 3 * cm])
    inp_table.setStyle(TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0), COLOR_BLUE),
        ("TEXTCOLOR",    (0, 0), (-1, 0), COLOR_WHITE),
        ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE",     (0, 0), (-1, -1), 8),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLOR_BG, COLOR_WHITE]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.lightgrey),
        ("LEFTPADDING",  (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING",   (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
    ]))
    story.append(inp_table)
    story.append(Spacer(1, 0.4 * cm))

    # ── SHAP feature impact ─────────────────────────────────────────────────
    if shap_dict:
        story.append(Paragraph("AI Explainability — Top Feature Impacts (SHAP)", h2))
        story.append(Paragraph(
            "SHAP (SHapley Additive exPlanations) values show how much each feature "
            "pushed the prediction toward or away from a positive outcome. "
            "Positive values increase predicted risk; negative values decrease it.",
            body,
        ))

        top_shap = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)[:10]
        shap_data  = [["Feature", "SHAP Value", "Direction"]]
        for feat, val in top_shap:
            direction = "▲ Increases Risk" if val > 0 else "▼ Decreases Risk"
            shap_data.append([feat, f"{val:+.4f}", direction])

        shap_table = Table(shap_data, colWidths=[8 * cm, 4 * cm, 5 * cm])
        shap_style = TableStyle([
            ("BACKGROUND",   (0, 0), (-1, 0), COLOR_BLUE),
            ("TEXTCOLOR",    (0, 0), (-1, 0), COLOR_WHITE),
            ("FONTNAME",     (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE",     (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [COLOR_BG, COLOR_WHITE]),
            ("GRID",         (0, 0), (-1, -1), 0.4, colors.lightgrey),
            ("LEFTPADDING",  (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING",   (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
        ])
        # Colour the direction cells
        for row_idx, (_, val) in enumerate(top_shap, start=1):
            cell_color = colors.HexColor("#FEF2F2") if val > 0 else colors.HexColor("#F0FDF4")
            text_color = COLOR_RED if val > 0 else COLOR_GREEN
            shap_style.add("BACKGROUND", (2, row_idx), (2, row_idx), cell_color)
            shap_style.add("TEXTCOLOR",  (2, row_idx), (2, row_idx), text_color)
            shap_style.add("FONTNAME",   (2, row_idx), (2, row_idx), "Helvetica-Bold")

        shap_table.setStyle(shap_style)
        story.append(shap_table)
        story.append(Spacer(1, 0.4 * cm))

    # ── Lifestyle recommendations ───────────────────────────────────────────
    story.append(Paragraph("Personalised Lifestyle Recommendations", h2))
    rec_outcome = "Positive (disease indicated)" if prediction == 1 else "Negative (no disease)"
    story.append(Paragraph(
        f"Based on the {rec_outcome} prediction for {disease_name}, "
        f"the following recommendations are provided:",
        body,
    ))

    for rec in recommendations:
        # strip emoji prefix for PDF cleanliness (optional)
        story.append(Paragraph(f"• {rec}", body))

    story.append(Spacer(1, 0.4 * cm))

    # ── Risk score summary ──────────────────────────────────────────────────
    story.append(Paragraph("Risk Score Summary", h2))
    bar_max   = 17 * cm
    filled    = bar_max * probability
    bar_data  = [[""]]
    bar_table = Table(bar_data, colWidths=[bar_max])
    bar_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.lightgrey),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    # Draw a filled bar via two nested tables
    inner_data  = [[""]]
    inner_table = Table(inner_data, colWidths=[filled], rowHeights=[0.5 * cm])
    inner_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), risk_col),
    ]))
    outer_table = Table([[inner_table, ""]], colWidths=[filled, bar_max - filled],
                        rowHeights=[0.5 * cm])
    outer_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.lightgrey),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING",(0, 0), (-1, -1), 0),
        ("TOPPADDING",  (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 0),
    ]))
    story.append(outer_table)
    story.append(Paragraph(
        f"Risk probability: <b>{pct}</b> — {risk_lbl}",
        ParagraphStyle("bar_label", parent=styles["Normal"],
                       fontSize=9, textColor=risk_col, spaceBefore=3),
    ))
    story.append(Spacer(1, 0.6 * cm))

    # ── Disclaimer ──────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=1, color=colors.lightgrey))
    story.append(Spacer(1, 0.2 * cm))
    disclaimer = (
        "⚕️ DISCLAIMER: This report is generated by a Machine Learning model for "
        "educational and informational purposes only. It does not constitute a medical "
        "diagnosis, clinical opinion, or professional health advice. The predictions "
        "presented here are probabilistic estimates and may not be accurate for every "
        "individual. Always consult a qualified healthcare professional for diagnosis, "
        "treatment, and medical decisions. Do not disregard professional medical advice "
        "or delay seeking it based on this report."
    )
    story.append(Paragraph(disclaimer, small))

    # ── Build ───────────────────────────────────────────────────────────────
    doc.build(story)
    return buf.getvalue()
