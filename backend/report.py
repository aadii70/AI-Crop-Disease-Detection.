"""PDF disease report generation with ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from backend.disease_info import normalize_language

_DEVANAGARI_FONT_CANDIDATES = [
    # Windows
    "C:/Windows/Fonts/Nirmala.ttf",
    # Linux
    "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
    "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Devanagari Sangam MN.ttc",
]

_font_cache: dict = {}


def _register_fonts():
    if _font_cache:
        return _font_cache
    _font_cache["body"] = "Helvetica"
    _font_cache["bold"] = "Helvetica-Bold"
    for candidate in _DEVANAGARI_FONT_CANDIDATES:
        path = Path(candidate)
        if path.is_file():
            try:
                pdfmetrics.registerFont(TTFont("Devanagari", str(path)))
                _font_cache["deva"] = "Devanagari"
                break
            except Exception:
                continue
    return _font_cache


def _escape(text) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _bullets(items) -> str:
    if not items:
        return "-"
    if isinstance(items, str):
        return _escape(items)
    return "<br/>".join(f"&bull; {_escape(item)}" for item in items)


def build_prediction_pdf(record: dict, kb, lang: str = "en", uploads_dir: Path | None = None) -> bytes:
    """Create a one-prediction PDF report and return the bytes."""
    lang = normalize_language(lang)
    fonts = _register_fonts()
    if lang != "en" and "deva" in fonts:
        body_font, bold_font = fonts["deva"], fonts["deva"]
    elif lang != "en":
        # No Devanagari font on this machine: fall back to English content
        lang = "en"
        body_font, bold_font = "Helvetica", "Helvetica-Bold"
    else:
        body_font, bold_font = "Helvetica", "Helvetica-Bold"

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontName=bold_font, fontSize=18, leading=22)
    heading_style = ParagraphStyle("HeadingX", parent=styles["Heading2"], fontName=bold_font, fontSize=13, leading=17, spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("BodyX", parent=styles["BodyText"], fontName=body_font, fontSize=10, leading=14)
    small_style = ParagraphStyle("SmallX", parent=styles["BodyText"], fontName=body_font, fontSize=8, leading=11, textColor=colors.grey)

    class_name = record.get("class_name")
    info = (kb.localize_class(class_name, lang) if class_name and kb else None) or {}

    status = record.get("status", "uncertain")
    status_label = {"healthy": "Healthy", "diseased": "Disease detected", "uncertain": "Uncertain - needs a clearer image"}.get(status, status)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Crop Disease Detection Report", author="AI-Based Crop Disease Detection System")
    story = []
    story.append(Paragraph("AI-Based Crop Disease Detection Report", title_style))
    story.append(Paragraph(
        f"Report ID: {record.get('id', '-')} &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} "
        f"&nbsp;|&nbsp; Language: {lang.upper()}", body_style))
    story.append(Spacer(1, 6 * mm))

    image_path = None
    stored = record.get("stored_image")
    if stored and uploads_dir:
        candidate = Path(uploads_dir) / stored
        if candidate.is_file():
            image_path = candidate

    summary_rows = [
        ["Result", status_label],
        ["Crop", info.get("crop") or record.get("crop") or "-"],
        ["Disease", info.get("disease") or record.get("disease") or "-"],
        ["Confidence", f"{float(record.get('confidence') or 0) * 100:.1f}%"],
        ["Disease type", info.get("disease_type", "-")],
        ["Severity", info.get("severity", "-")],
        ["Model", record.get("model_architecture", "-")],
    ]
    table_data = [[Paragraph(f"<b>{_escape(k)}</b>", body_style), Paragraph(_escape(v), body_style)] for k, v in summary_rows]
    summary_table = Table(table_data, colWidths=[42 * mm, 120 * mm])
    summary_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F1F5F9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))

    if image_path:
        try:
            img = RLImage(str(image_path), width=70 * mm, height=70 * mm, kind="proportional")
            pair = Table([[img, summary_table]], colWidths=[75 * mm, 90 * mm])
            pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
            story.append(pair)
        except Exception:
            story.append(summary_table)
    else:
        story.append(summary_table)

    if record.get("warning"):
        story.append(Spacer(1, 4 * mm))
        story.append(Paragraph(f"<b>Warning:</b> {_escape(record['warning'])}", body_style))

    if info:
        story.append(Paragraph("Disease information", heading_style))
        for label, key, formatter in (
            ("Description", "description", None),
            ("Symptoms", "symptoms", _bullets),
            ("Causes", "causes", None),
            ("Prevention", "prevention", _bullets),
            ("Organic treatment", "organic_treatment", _bullets),
            ("Chemical treatment", "chemical_treatment", _bullets),
            ("Fertilizer recommendation", "fertilizer", None),
        ):
            value = info.get(key)
            if not value:
                continue
            text = formatter(value) if formatter else _escape(value)
            story.append(Paragraph(f"<b>{label}</b>", body_style))
            story.append(Paragraph(text, body_style))
            story.append(Spacer(1, 2 * mm))

    top_k = record.get("top_k") or []
    if top_k:
        story.append(Paragraph("Top predictions", heading_style))
        rows = [["Rank", "Class", "Confidence"]]
        for i, item in enumerate(top_k[:5], start=1):
            rows.append([str(i), item.get("class_name", "-"), f"{float(item.get('confidence', 0)) * 100:.1f}%"])
        t = Table(rows, colWidths=[15 * mm, 110 * mm, 35 * mm])
        t.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("FONTNAME", (0, 0), (-1, -1), body_font),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        story.append(t)

    story.append(Spacer(1, 8 * mm))
    disclaimer = kb.meta.get("disclaimer") if kb else None
    story.append(Paragraph(
        _escape(disclaimer or "This report is decision support only. Confirm the diagnosis with a local agricultural extension officer before using any pesticide."),
        small_style))

    doc.build(story)
    return buffer.getvalue()
