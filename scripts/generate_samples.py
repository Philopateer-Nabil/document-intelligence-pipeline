#!/usr/bin/env python3
"""Generate realistic synthetic documents for testing and evaluation.

Creates invoices, receipts, and forms as both PDF and PNG using reportlab,
with matching ground truth JSON annotations.  Some variants include scan
artifacts (noise, skew, slight blur) to test preprocessing robustness.
"""

from __future__ import annotations

import json
import random
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLES_DIR = DATA_DIR / "samples"
GROUND_TRUTH_DIR = DATA_DIR / "ground_truth"


# ── PDF → PIL image conversion ─────────────────────────────────────────


def _pdf_bytes_to_image(pdf_bytes: bytes, dpi: int = 200) -> Image.Image:
    """Convert in-memory PDF bytes to a PIL Image.

    Tries pdf2image (poppler) first, falls back to a simple PyMuPDF/fitz
    render, and finally to a pure-Pillow placeholder.
    """
    try:
        from pdf2image import convert_from_bytes

        images = convert_from_bytes(pdf_bytes, dpi=dpi)
        return images[0]
    except Exception:
        pass

    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page = doc[0]
        pix = page.get_pixmap(dpi=dpi)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    except Exception:
        pass

    # Last resort: we still have the PDF on disk — caller will save it.
    # Return a blank white page so the PNG is at least valid.
    return Image.new("RGB", (int(8.5 * dpi), int(11 * dpi)), "white")


# ── Scan artifact simulation ───────────────────────────────────────────


def add_scan_noise(img: Image.Image, intensity: float = 0.03) -> Image.Image:
    """Add Gaussian noise to simulate a scanned document."""
    arr = np.array(img, dtype=np.float32)
    noise = np.random.default_rng(42).normal(0, intensity * 255, arr.shape)
    noisy = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


def add_scan_skew(img: Image.Image, angle: float = 1.5) -> Image.Image:
    """Rotate image slightly to simulate scanner skew."""
    return img.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255), expand=False)


def add_slight_blur(img: Image.Image, radius: float = 0.5) -> Image.Image:
    """Apply slight Gaussian blur to simulate scanner focus."""
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def simulate_scan(img: Image.Image) -> Image.Image:
    """Apply combined scan artifacts: slight skew, noise, blur."""
    angle = random.uniform(0.8, 2.0)
    img = add_scan_skew(img, angle)
    img = add_scan_noise(img, intensity=random.uniform(0.02, 0.04))
    img = add_slight_blur(img, radius=random.uniform(0.3, 0.7))
    return img


# ── Invoice generators ─────────────────────────────────────────────────


def generate_invoice_1() -> tuple[bytes, dict]:
    """Professional invoice with a bordered line-item table."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle("InvTitle", parent=styles["Heading1"], fontSize=22, spaceAfter=6)
    normal = styles["Normal"]

    elements = []
    elements.append(Paragraph("ACME Corporation", title_style))
    elements.append(Paragraph("123 Business Ave, Suite 100", normal))
    elements.append(Paragraph("New York, NY 10001", normal))
    elements.append(Paragraph("Phone: (555) 123-4567", normal))
    elements.append(Spacer(1, 0.3 * inch))

    inv_num = "INV-2024-001"
    inv_date = "01/15/2024"
    due_date = "02/15/2024"

    meta_data = [
        ["Invoice Number:", inv_num, "Date:", inv_date],
        ["Due Date:", due_date, "Terms:", "Net 30"],
    ]
    meta_table = Table(meta_data, colWidths=[1.3 * inch, 1.8 * inch, 0.9 * inch, 1.5 * inch])
    meta_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(meta_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("<b>Bill To:</b>", normal))
    elements.append(Paragraph("Widget Corp", normal))
    elements.append(Paragraph("456 Customer Rd, Chicago, IL 60601", normal))
    elements.append(Spacer(1, 0.3 * inch))

    # Line items table
    items = [
        ("Web Development Services", 40, 150.00, 6000.00),
        ("UI/UX Design", 20, 125.00, 2500.00),
        ("Server Setup & Configuration", 10, 200.00, 2000.00),
        ("Technical Documentation", 8, 100.00, 800.00),
    ]

    table_data = [["Description", "Qty", "Unit Price", "Total"]]
    for desc, qty, price, total in items:
        table_data.append([desc, str(qty), f"${price:,.2f}", f"${total:,.2f}"])

    subtotal = sum(i[3] for i in items)
    tax = round(subtotal * 0.08, 2)
    grand_total = subtotal + tax

    table_data.append(["", "", "Subtotal:", f"${subtotal:,.2f}"])
    table_data.append(["", "", "Tax (8%):", f"${tax:,.2f}"])
    table_data.append(["", "", "Total:", f"${grand_total:,.2f}"])

    item_table = Table(
        table_data,
        colWidths=[3.2 * inch, 0.7 * inch, 1.2 * inch, 1.2 * inch],
    )
    item_table.setStyle(
        TableStyle(
            [
                # Header row
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c3e50")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                # Body grid
                ("GRID", (0, 0), (-1, len(items)), 0.5, colors.grey),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, len(items)),
                    [colors.white, colors.HexColor("#ecf0f1")],
                ),
                # Totals section
                ("FONTNAME", (2, len(items) + 1), (2, -1), "Helvetica-Bold"),
                ("LINEABOVE", (2, len(items) + 1), (-1, len(items) + 1), 1, colors.grey),
                ("FONTNAME", (2, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (2, -1), (-1, -1), 12),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(item_table)
    elements.append(Spacer(1, 0.4 * inch))
    elements.append(Paragraph("Payment Terms: Net 30", normal))
    elements.append(Spacer(1, 0.3 * inch))
    elements.append(
        Paragraph(
            "<i>Thank you for your business!</i>",
            ParagraphStyle("Footer", parent=normal, textColor=colors.grey),
        )
    )

    doc.build(elements)
    pdf_bytes = buf.getvalue()

    gt = {
        "document_type": "invoice",
        "fields": {
            "vendor_name": {"name": "vendor_name", "value": "ACME Corporation", "confidence": 1.0},
            "invoice_number": {"name": "invoice_number", "value": inv_num, "confidence": 1.0},
            "date": {"name": "date", "value": "2024-01-15", "confidence": 1.0},
            "subtotal": {"name": "subtotal", "value": subtotal, "confidence": 1.0},
            "tax": {"name": "tax", "value": tax, "confidence": 1.0},
            "total": {"name": "total", "value": grand_total, "confidence": 1.0},
        },
        "key_value_pairs": [
            {"key": "Invoice Number", "value": inv_num, "confidence": 1.0},
            {"key": "Date", "value": inv_date, "confidence": 1.0},
            {"key": "Due Date", "value": due_date, "confidence": 1.0},
            {"key": "Terms", "value": "Net 30", "confidence": 1.0},
        ],
        "line_items": [
            {
                "description": desc,
                "quantity": qty,
                "unit_price": price,
                "total": total,
                "confidence": 1.0,
            }
            for desc, qty, price, total in items
        ],
        "tables": [],
    }

    return pdf_bytes, gt


def generate_invoice_2() -> tuple[bytes, dict]:
    """Minimalist SaaS invoice with two line items."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("InvTitle2", parent=styles["Heading1"], fontSize=20, spaceAfter=4)
    normal = styles["Normal"]

    elements = []
    elements.append(Paragraph("TechStart Solutions", title_style))
    elements.append(Paragraph("789 Innovation Blvd, San Francisco, CA 94102", normal))
    elements.append(Spacer(1, 0.25 * inch))

    inv_num = "TS-2024-0042"
    inv_date = "March 10, 2024"

    elements.append(Paragraph(f"<b>Invoice #:</b> {inv_num}", normal))
    elements.append(Paragraph(f"<b>Date:</b> {inv_date}", normal))
    elements.append(Spacer(1, 0.3 * inch))

    items = [
        ("Monthly SaaS Subscription", 1, 499.00, 499.00),
        ("Premium Support Package", 1, 199.00, 199.00),
    ]

    table_data = [["Item", "Qty", "Price", "Amount"]]
    for desc, qty, price, total in items:
        table_data.append([desc, str(qty), f"${price:.2f}", f"${total:.2f}"])

    grand_total = sum(i[3] for i in items)
    table_data.append(["", "", "Total:", f"${grand_total:.2f}"])

    item_table = Table(
        table_data,
        colWidths=[3.5 * inch, 0.6 * inch, 1.0 * inch, 1.0 * inch],
    )
    item_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#34495e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("GRID", (0, 0), (-1, len(items)), 0.5, colors.lightgrey),
                ("FONTNAME", (2, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (2, -1), (-1, -1), 12),
                ("LINEABOVE", (2, -1), (-1, -1), 1, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(item_table)

    doc.build(elements)
    pdf_bytes = buf.getvalue()

    gt = {
        "document_type": "invoice",
        "fields": {
            "vendor_name": {
                "name": "vendor_name",
                "value": "TechStart Solutions",
                "confidence": 1.0,
            },
            "invoice_number": {"name": "invoice_number", "value": inv_num, "confidence": 1.0},
            "date": {"name": "date", "value": "2024-03-10", "confidence": 1.0},
            "total": {"name": "total", "value": grand_total, "confidence": 1.0},
        },
        "key_value_pairs": [
            {"key": "Invoice #", "value": inv_num, "confidence": 1.0},
            {"key": "Date", "value": inv_date, "confidence": 1.0},
        ],
        "line_items": [
            {
                "description": desc,
                "quantity": float(qty),
                "unit_price": price,
                "total": total,
                "confidence": 1.0,
            }
            for desc, qty, price, total in items
        ],
        "tables": [],
    }

    return pdf_bytes, gt


# ── Receipt generators ─────────────────────────────────────────────────


def generate_receipt_1() -> tuple[bytes, dict]:
    """Grocery store receipt — narrow page, many line items."""
    page_w = 3.2 * inch
    page_h = 9 * inch
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=(page_w, page_h),
        topMargin=0.3 * inch,
        bottomMargin=0.3 * inch,
        leftMargin=0.25 * inch,
        rightMargin=0.25 * inch,
    )
    styles = getSampleStyleSheet()
    center_style = ParagraphStyle("RcptCenter", parent=styles["Normal"], alignment=1, fontSize=9)
    title_style = ParagraphStyle(
        "RcptTitle", parent=styles["Heading2"], alignment=1, fontSize=14, spaceAfter=2
    )
    item_style = ParagraphStyle("RcptItem", parent=styles["Normal"], fontSize=8, leading=10)

    elements = []
    elements.append(Paragraph("FRESH MART", title_style))
    elements.append(Paragraph("321 Grocery Lane, Portland, OR", center_style))
    elements.append(Paragraph("Tel: (503) 555-7890", center_style))
    elements.append(Spacer(1, 0.15 * inch))

    elements.append(Paragraph("Date: 12/28/2024 &nbsp; Time: 14:32", item_style))
    elements.append(Paragraph("Cashier: Sarah &nbsp; Terminal: 03", item_style))
    elements.append(Paragraph("Receipt #: R-98765", item_style))
    elements.append(Spacer(1, 0.1 * inch))

    items = [
        ("Organic Bananas", 1, None, 1.29),
        ("Whole Wheat Bread", 1, None, 3.49),
        ("Almond Milk 64oz", 2, 4.99, 9.98),
        ("Greek Yogurt", 3, 1.79, 5.37),
        ("Chicken Breast 2lb", 1, None, 8.99),
        ("Brown Rice 5lb", 1, None, 6.49),
        ("Fresh Spinach", 1, None, 3.99),
    ]

    col_w = [1.7 * inch, 0.8 * inch]
    item_rows = []
    for desc, qty, price, total in items:
        if qty > 1 and price is not None:
            item_rows.append([f"{desc}  {qty}x${price:.2f}", f"${total:.2f}"])
        else:
            item_rows.append([desc, f"${total:.2f}"])

    item_table = Table(item_rows, colWidths=col_w)
    item_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    elements.append(item_table)
    elements.append(Spacer(1, 0.1 * inch))

    subtotal = sum(i[3] for i in items)
    tax = round(subtotal * 0.065, 2)
    grand_total = round(subtotal + tax, 2)

    totals_data = [
        ["Subtotal:", f"${subtotal:.2f}"],
        ["Tax (6.5%):", f"${tax:.2f}"],
        ["TOTAL:", f"${grand_total:.2f}"],
    ]
    totals_table = Table(totals_data, colWidths=col_w)
    totals_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, -1), (-1, -1), 10),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    elements.append(totals_table)
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph("Payment: Visa ***1234", item_style))
    elements.append(Spacer(1, 0.15 * inch))
    elements.append(Paragraph("Thank you for shopping!", center_style))

    doc.build(elements)
    pdf_bytes = buf.getvalue()

    gt = {
        "document_type": "receipt",
        "fields": {
            "vendor_name": {"name": "vendor_name", "value": "FRESH MART", "confidence": 1.0},
            "date": {"name": "date", "value": "2024-12-28", "confidence": 1.0},
            "subtotal": {"name": "subtotal", "value": subtotal, "confidence": 1.0},
            "tax": {"name": "tax", "value": tax, "confidence": 1.0},
            "total": {"name": "total", "value": grand_total, "confidence": 1.0},
        },
        "key_value_pairs": [
            {"key": "Receipt #", "value": "R-98765", "confidence": 1.0},
            {"key": "Payment", "value": "Visa ***1234", "confidence": 1.0},
        ],
        "line_items": [
            {
                "description": desc,
                "quantity": float(qty),
                "unit_price": price,
                "total": total,
                "confidence": 1.0,
            }
            for desc, qty, price, total in items
        ],
        "tables": [],
    }

    return pdf_bytes, gt


def generate_receipt_2() -> tuple[bytes, dict]:
    """Restaurant receipt."""
    page_w = 3.2 * inch
    page_h = 7 * inch
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=(page_w, page_h),
        topMargin=0.3 * inch,
        bottomMargin=0.3 * inch,
        leftMargin=0.25 * inch,
        rightMargin=0.25 * inch,
    )
    styles = getSampleStyleSheet()
    center_style = ParagraphStyle("RcptCenter", parent=styles["Normal"], alignment=1, fontSize=9)
    title_style = ParagraphStyle(
        "RcptTitle", parent=styles["Heading2"], alignment=1, fontSize=14, spaceAfter=2
    )
    item_style = ParagraphStyle("RcptItem", parent=styles["Normal"], fontSize=8, leading=10)

    elements = []
    elements.append(Paragraph("BELLA ITALIA", title_style))
    elements.append(Paragraph("45 Restaurant Row, New York, NY", center_style))
    elements.append(Spacer(1, 0.15 * inch))

    elements.append(Paragraph("Date: 03/15/2024", item_style))
    elements.append(Paragraph("Server: Marco &nbsp; Table: 7", item_style))
    elements.append(Spacer(1, 0.1 * inch))

    items = [
        ("Bruschetta", 1, None, 12.00),
        ("Margherita Pizza", 1, None, 18.00),
        ("Pasta Carbonara", 1, None, 22.00),
        ("Tiramisu", 1, None, 10.00),
        ("Sparkling Water", 2, 4.00, 8.00),
    ]

    col_w = [1.7 * inch, 0.8 * inch]
    item_rows = []
    for desc, qty, price, total in items:
        if qty > 1 and price is not None:
            item_rows.append([f"{desc}  {qty}x${price:.2f}", f"${total:.2f}"])
        else:
            item_rows.append([desc, f"${total:.2f}"])

    item_table = Table(item_rows, colWidths=col_w)
    item_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    elements.append(item_table)
    elements.append(Spacer(1, 0.1 * inch))

    subtotal = sum(i[3] for i in items)
    tax = round(subtotal * 0.08875, 2)
    grand_total = round(subtotal + tax, 2)

    totals_data = [
        ["Subtotal:", f"${subtotal:.2f}"],
        ["Tax:", f"${tax:.2f}"],
        ["Total:", f"${grand_total:.2f}"],
    ]
    totals_table = Table(totals_data, colWidths=col_w)
    totals_table.setStyle(
        TableStyle(
            [
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ALIGN", (-1, 0), (-1, -1), "RIGHT"),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, -1), (-1, -1), 10),
                ("LINEABOVE", (0, 0), (-1, 0), 0.5, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    elements.append(totals_table)

    doc.build(elements)
    pdf_bytes = buf.getvalue()

    gt = {
        "document_type": "receipt",
        "fields": {
            "vendor_name": {"name": "vendor_name", "value": "BELLA ITALIA", "confidence": 1.0},
            "date": {"name": "date", "value": "2024-03-15", "confidence": 1.0},
            "subtotal": {"name": "subtotal", "value": subtotal, "confidence": 1.0},
            "tax": {"name": "tax", "value": tax, "confidence": 1.0},
            "total": {"name": "total", "value": grand_total, "confidence": 1.0},
        },
        "key_value_pairs": [],
        "line_items": [
            {
                "description": desc,
                "quantity": float(qty),
                "unit_price": price,
                "total": total,
                "confidence": 1.0,
            }
            for desc, qty, price, total in items
        ],
        "tables": [],
    }

    return pdf_bytes, gt


# ── Form generators ────────────────────────────────────────────────────


def generate_form_1() -> tuple[bytes, dict]:
    """Registration form with labelled fields and underlines."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FormTitle", parent=styles["Heading1"], fontSize=20, alignment=1, spaceAfter=20
    )

    elements = []
    elements.append(Paragraph("REGISTRATION FORM", title_style))
    elements.append(Spacer(1, 0.2 * inch))

    fields = [
        ("Name", "John Michael Smith"),
        ("Date of Birth", "05/20/1990"),
        ("Email", "john.smith@email.com"),
        ("Phone", "(555) 987-6543"),
        ("Address", "742 Evergreen Terrace, Springfield, IL 62704"),
        ("Occupation", "Software Engineer"),
    ]

    table_data = [[f"{label}:", value] for label, value in fields]
    form_table = Table(table_data, colWidths=[1.8 * inch, 4.5 * inch])
    form_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("LINEBELOW", (1, 0), (1, -1), 0.5, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ]
        )
    )
    elements.append(form_table)

    doc.build(elements)
    pdf_bytes = buf.getvalue()

    gt = {
        "document_type": "form",
        "fields": {},
        "key_value_pairs": [
            {"key": label, "value": value, "confidence": 1.0} for label, value in fields
        ],
        "line_items": [],
        "tables": [],
    }

    return pdf_bytes, gt


def generate_form_2() -> tuple[bytes, dict]:
    """Membership application form."""
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.5 * inch, bottomMargin=0.5 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "FormTitle2", parent=styles["Heading1"], fontSize=20, alignment=1, spaceAfter=10
    )
    normal = styles["Normal"]

    elements = []
    elements.append(Paragraph("MEMBERSHIP APPLICATION", title_style))
    elements.append(Spacer(1, 0.1 * inch))

    elements.append(Paragraph("<b>Date:</b> 04/01/2024", normal))
    elements.append(Paragraph("<b>Application #:</b> APP-2024-0512", normal))
    elements.append(Spacer(1, 0.25 * inch))

    fields = [
        ("Full Name", "Emily R. Johnson"),
        ("Email", "emily.johnson@company.com"),
        ("Phone", "(312) 555-0199"),
        ("Company", "Global Dynamics Inc."),
        ("Title", "VP of Engineering"),
        ("Membership Type", "Premium Annual"),
    ]

    table_data = [[f"{label}:", value] for label, value in fields]
    form_table = Table(table_data, colWidths=[1.8 * inch, 4.5 * inch])
    form_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("LINEBELOW", (1, 0), (1, -1), 0.5, colors.grey),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
            ]
        )
    )
    elements.append(form_table)

    doc.build(elements)
    pdf_bytes = buf.getvalue()

    gt = {
        "document_type": "form",
        "fields": {},
        "key_value_pairs": [
            {"key": "Date", "value": "04/01/2024", "confidence": 1.0},
            {"key": "Application #", "value": "APP-2024-0512", "confidence": 1.0},
        ]
        + [{"key": label, "value": value, "confidence": 1.0} for label, value in fields],
        "line_items": [],
        "tables": [],
    }

    return pdf_bytes, gt


# ── Main ───────────────────────────────────────────────────────────────


def main() -> None:
    """Generate all sample documents with ground truth."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)

    generators: list[tuple[str, callable, str | None]] = [
        ("invoice_clean_01", generate_invoice_1, None),
        ("invoice_scanned_02", generate_invoice_1, "scan"),
        ("invoice_noisy_03", generate_invoice_1, "noise"),
        ("invoice_clean_04", generate_invoice_2, None),
        ("invoice_skewed_05", generate_invoice_2, "skew"),
        ("receipt_clean_01", generate_receipt_1, None),
        ("receipt_scanned_02", generate_receipt_1, "scan"),
        ("receipt_clean_03", generate_receipt_2, None),
        ("receipt_noisy_04", generate_receipt_2, "noise"),
        ("form_clean_01", generate_form_1, None),
        ("form_scanned_02", generate_form_2, "scan"),
        ("form_clean_03", generate_form_2, None),
    ]

    for name, gen_func, augmentation in generators:
        print(f"Generating {name}...")
        pdf_bytes, gt = gen_func()

        # Save PDF
        pdf_path = SAMPLES_DIR / f"{name}.pdf"
        pdf_path.write_bytes(pdf_bytes)

        # Render to PNG
        img = _pdf_bytes_to_image(pdf_bytes)

        if augmentation == "scan":
            img = simulate_scan(img)
        elif augmentation == "noise":
            img = add_scan_noise(img, intensity=0.03)
        elif augmentation == "skew":
            img = add_scan_skew(img, angle=random.uniform(1.5, 3.0))

        img.save(SAMPLES_DIR / f"{name}.png")

        # Save ground truth
        gt_path = GROUND_TRUTH_DIR / f"{name}.json"
        gt_path.write_text(json.dumps(gt, indent=2), encoding="utf-8")

    print(f"\nGenerated {len(generators)} samples in {SAMPLES_DIR}")
    print("  - PDF originals + PNG renders (some with scan artifacts)")
    print(f"Ground truth annotations in {GROUND_TRUTH_DIR}")


if __name__ == "__main__":
    main()
