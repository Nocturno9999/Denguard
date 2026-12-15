"""Build a printable screening report in memory."""

from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#0B2545")
BLUE = colors.HexColor("#0B4F7A")
FONT = "ScreeningReport"


def build_pdf_report(
    patient_rows: list[tuple[str, str]],
    cbc_rows: list[tuple[str, str]],
    score: float,
    threshold: float,
    outcome: str,
    screened_at: datetime,
    notice: str,
) -> bytes:
    font_path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
    if FONT not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT, str(font_path)))

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=A4, leftMargin=42, rightMargin=42, topMargin=36,
        bottomMargin=36, title="Dengue Screening Report",
    )
    body = ParagraphStyle("Body", fontName=FONT, fontSize=9, leading=13, textColor=NAVY)
    heading = ParagraphStyle("Heading", parent=body, fontSize=11, leading=16, textColor=BLUE)
    title = ParagraphStyle("Title", parent=body, fontSize=21, leading=28, textColor=BLUE)

    def paragraph(value: str, style: ParagraphStyle = body) -> Paragraph:
        return Paragraph(escape(value), style)

    def data_table(rows: list[tuple[str, str]]) -> Table:
        table = Table(
            [[paragraph(label, body), paragraph(value, body)] for label, value in rows],
            colWidths=[document.width * 0.58, document.width * 0.42],
            hAlign="LEFT",
        )
        table.setStyle(TableStyle([
            ("ROWBACKGROUNDS", (0, 0), (-1, -1), [colors.HexColor("#EFF7FC"), colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        return table

    document.build([
        paragraph("Dengue Screening Report", title),
        paragraph(screened_at.strftime("Screened on %d %b %Y at %H:%M %Z")),
        Spacer(1, 12),
        paragraph(outcome, heading),
        paragraph(f"Model score {score:.1%}  |  Screening threshold {threshold:.0%}  |  Tuned AdaBoost"),
        paragraph(notice),
        Spacer(1, 12),
        paragraph("Patient Details", heading),
        data_table(patient_rows),
        Spacer(1, 12),
        paragraph("Submitted CBC Values", heading),
        data_table(cbc_rows),
    ])
    return output.getvalue()
