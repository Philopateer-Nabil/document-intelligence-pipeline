"""Metadata extraction: dates, totals, vendor info using regex + spatial context."""

from __future__ import annotations

import re
from datetime import datetime

import structlog

from doc_intelligence.config import ExtractionConfig
from doc_intelligence.models import (
    BoundingBox,
    DocumentRegion,
    ExtractedField,
    KeyValuePair,
    OCRWord,
    RegionType,
)

logger = structlog.get_logger()

DATE_PATTERNS = [
    (re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{4})\b"), ["%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y"]),
    (re.compile(r"\b(\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"), ["%Y-%m-%d", "%Y/%m/%d"]),
    (
        re.compile(
            r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
            re.IGNORECASE,
        ),
        ["%B %d, %Y", "%b %d, %Y", "%B %d %Y", "%b. %d, %Y"],
    ),
]

CURRENCY_RE = re.compile(r"\$\s?(\d{1,3}(?:,\d{3})*(?:\.\d{2}))")
INVOICE_NUM_RE = re.compile(
    r"(?:INV|inv|Invoice|INVOICE)[- #:]*([A-Z0-9][\w-]{2,20})",
    re.IGNORECASE,
)
RECEIPT_NUM_RE = re.compile(
    r"(?:Receipt|REC|Trans(?:action)?)[- #:]*([A-Z0-9][\w-]{2,20})",
    re.IGNORECASE,
)
PHONE_RE = re.compile(r"\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")
EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")


class MetadataExtractor:
    """Extract document metadata: dates, amounts, identifiers, and contact info."""

    def __init__(self, config: ExtractionConfig | None = None):
        self.config = config or ExtractionConfig()

    def extract(
        self,
        regions: list[DocumentRegion],
        all_words: list[OCRWord],
        kv_pairs: list[KeyValuePair],
    ) -> dict[str, ExtractedField]:
        """Extract metadata fields from OCR output and key-value pairs."""
        logger.info("extraction.metadata.start")
        fields: dict[str, ExtractedField] = {}

        full_text = " ".join(w.text for w in all_words)

        # Extract from key-value pairs first (higher confidence)
        kv_fields = self._fields_from_kv(kv_pairs)
        fields.update(kv_fields)

        # Extract dates
        if "date" not in fields and "invoice_date" not in fields:
            date_field = self._extract_date(full_text, all_words)
            if date_field:
                fields["date"] = date_field

        # Extract totals/amounts
        if "total" not in fields:
            total = self._extract_total(full_text, all_words)
            if total:
                fields["total"] = total

        # Extract identifiers
        if "invoice_number" not in fields:
            inv_num = self._extract_pattern(
                full_text,
                INVOICE_NUM_RE,
                "invoice_number",
                all_words,
            )
            if inv_num:
                fields["invoice_number"] = inv_num

        if "receipt_number" not in fields:
            rec_num = self._extract_pattern(
                full_text,
                RECEIPT_NUM_RE,
                "receipt_number",
                all_words,
            )
            if rec_num:
                fields["receipt_number"] = rec_num

        # Extract vendor/store name from header
        if "vendor_name" not in fields:
            vendor = self._extract_vendor(regions)
            if vendor:
                fields["vendor_name"] = vendor

        # Extract contact info
        phone = self._extract_pattern(full_text, PHONE_RE, "phone", all_words)
        if phone and "phone" not in fields:
            fields["phone"] = phone

        email = self._extract_pattern(full_text, EMAIL_RE, "email", all_words)
        if email and "email" not in fields:
            fields["email"] = email

        logger.info("extraction.metadata.complete", field_count=len(fields))
        return fields

    def _fields_from_kv(self, kv_pairs: list[KeyValuePair]) -> dict[str, ExtractedField]:
        """Convert relevant key-value pairs into named fields."""
        fields: dict[str, ExtractedField] = {}
        field_map = {
            "invoice": "invoice_number",
            "invoice no": "invoice_number",
            "invoice number": "invoice_number",
            "invoice #": "invoice_number",
            "receipt": "receipt_number",
            "receipt no": "receipt_number",
            "receipt number": "receipt_number",
            "date": "date",
            "invoice date": "invoice_date",
            "due date": "due_date",
            "order date": "order_date",
            "total": "total",
            "grand total": "total",
            "amount due": "amount_due",
            "subtotal": "subtotal",
            "sub total": "subtotal",
            "tax": "tax",
            "sales tax": "tax",
            "vat": "tax",
            "payment method": "payment_method",
            "payment terms": "payment_terms",
            "terms": "payment_terms",
            "bill to": "bill_to",
            "ship to": "ship_to",
            "from": "vendor_name",
            "vendor": "vendor_name",
            "customer": "customer_name",
            "store": "vendor_name",
            "phone": "phone",
            "email": "email",
        }

        for pair in kv_pairs:
            key_lower = pair.key.lower().strip()
            field_name = field_map.get(key_lower)
            if field_name and field_name not in fields:
                value = pair.value

                # Try to parse numeric values for amount fields
                parsed = value
                if field_name in ("total", "subtotal", "tax", "amount_due"):
                    parsed = self._parse_amount(value)

                fields[field_name] = ExtractedField(
                    name=field_name,
                    value=parsed,
                    confidence=pair.confidence,
                    bbox=pair.value_bbox,
                    source="key_value",
                )

        return fields

    def _extract_date(
        self,
        text: str,
        words: list[OCRWord],
    ) -> ExtractedField | None:
        """Extract the first valid date from the text."""
        for pattern, formats in DATE_PATTERNS:
            match = pattern.search(text)
            if not match:
                continue
            date_str = match.group(1)
            for fmt in formats:
                try:
                    parsed = datetime.strptime(date_str, fmt)
                    bbox = self._find_word_bbox(date_str, words)
                    return ExtractedField(
                        name="date",
                        value=parsed.strftime("%Y-%m-%d"),
                        confidence=0.8,
                        bbox=bbox,
                        source="regex",
                    )
                except ValueError:
                    continue
        return None

    def _extract_total(
        self,
        text: str,
        words: list[OCRWord],
    ) -> ExtractedField | None:
        """Extract the largest currency amount as the total."""
        amounts = CURRENCY_RE.findall(text)
        if not amounts:
            return None

        parsed = []
        for a in amounts:
            try:
                parsed.append(float(a.replace(",", "")))
            except ValueError:
                continue

        if not parsed:
            return None

        total = max(parsed)
        total_str = f"${total:,.2f}"
        bbox = self._find_word_bbox(total_str, words)

        return ExtractedField(
            name="total",
            value=total,
            confidence=0.6,
            bbox=bbox,
            source="regex_heuristic",
        )

    @staticmethod
    def _extract_pattern(
        text: str,
        pattern: re.Pattern,
        field_name: str,
        words: list[OCRWord],
    ) -> ExtractedField | None:
        """Extract a field by regex pattern match."""
        match = pattern.search(text)
        if not match:
            return None

        value = match.group(1) if match.lastindex else match.group(0)
        return ExtractedField(
            name=field_name,
            value=value,
            confidence=0.7,
            source="regex",
        )

    @staticmethod
    def _extract_vendor(regions: list[DocumentRegion]) -> ExtractedField | None:
        """Extract vendor/store name from header region (first prominent text)."""
        headers = [r for r in regions if r.region_type == RegionType.HEADER]
        if not headers:
            return None

        header = headers[0]
        if not header.words:
            return None

        # Use the first line of text in the header as vendor name
        first_line_y = header.words[0].bbox.y
        first_line_words = [w for w in header.words if abs(w.bbox.y - first_line_y) < 15]
        first_line_words.sort(key=lambda w: w.bbox.x)

        vendor = " ".join(w.text for w in first_line_words).strip()
        if not vendor or len(vendor) < 2:
            return None

        avg_conf = sum(w.confidence for w in first_line_words) / len(first_line_words)
        return ExtractedField(
            name="vendor_name",
            value=vendor,
            confidence=avg_conf * 0.7,
            bbox=first_line_words[0].bbox,
            source="header_heuristic",
        )

    @staticmethod
    def _parse_amount(text: str) -> str | float:
        """Try to parse a currency string into a float."""
        clean = text.replace("$", "").replace(",", "").strip()
        try:
            return float(clean)
        except ValueError:
            return text

    @staticmethod
    def _find_word_bbox(text: str, words: list[OCRWord]) -> BoundingBox | None:
        """Find the bounding box of a word matching the given text."""
        for w in words:
            if text in w.text or w.text in text:
                return w.bbox
        return None
