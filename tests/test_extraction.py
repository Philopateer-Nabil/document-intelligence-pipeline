"""Tests for extraction modules: key-value, table, line items, metadata."""

from __future__ import annotations

from doc_intelligence.extraction.extractor import StructuredExtractor
from doc_intelligence.extraction.key_value import KeyValueExtractor
from doc_intelligence.extraction.line_items import LineItemExtractor
from doc_intelligence.extraction.metadata import MetadataExtractor
from doc_intelligence.extraction.table import TableExtractor
from doc_intelligence.models import (
    BoundingBox,
    DocumentRegion,
    DocumentType,
    OCRWord,
    RegionType,
)


def _w(text: str, x: float, y: float, w: float = 60, h: float = 18, conf: float = 0.9) -> OCRWord:
    return OCRWord(text=text, bbox=BoundingBox(x=x, y=y, width=w, height=h), confidence=conf)


class TestKeyValueExtractor:
    def test_extract_from_kv_region(self):
        words = [
            _w("Invoice", 50, 30, w=70),
            _w("Number:", 125, 30, w=70),
            _w("INV-001", 210, 30, w=80),
        ]
        region = DocumentRegion(
            region_type=RegionType.KEY_VALUE,
            bbox=BoundingBox(x=50, y=30, width=240, height=20),
            words=words,
            confidence=0.9,
        )
        extractor = KeyValueExtractor()
        pairs = extractor.extract([region], words)

        assert len(pairs) >= 1
        # Should find "Invoice Number" -> "INV-001"
        inv_pair = next((p for p in pairs if "INV-001" in p.value), None)
        assert inv_pair is not None

    def test_extract_scans_for_labels(self):
        words = [
            _w("Date:", 50, 60, w=45),
            _w("01/15/2024", 105, 60, w=100),
        ]
        extractor = KeyValueExtractor()
        pairs = extractor.extract([], words)

        assert any(p.key.lower() == "date" for p in pairs)

    def test_no_pairs_for_random_text(self):
        words = [
            _w("Hello", 50, 100),
            _w("world", 120, 100),
        ]
        extractor = KeyValueExtractor()
        pairs = extractor.extract([], words)
        assert len(pairs) == 0


class TestTableExtractor:
    def test_extract_simple_table(self):
        # Header row
        words_r0 = [
            _w("Name", 50, 100),
            _w("Qty", 200, 100),
            _w("Price", 350, 100),
        ]
        # Data rows
        words_r1 = [
            _w("Widget", 50, 130),
            _w("5", 200, 130),
            _w("$10.00", 350, 130),
        ]
        words_r2 = [
            _w("Gadget", 50, 160),
            _w("3", 200, 160),
            _w("$20.00", 350, 160),
        ]
        all_words = words_r0 + words_r1 + words_r2

        region = DocumentRegion(
            region_type=RegionType.TABLE,
            bbox=BoundingBox(x=40, y=90, width=400, height=90),
            words=all_words,
            confidence=0.85,
        )

        extractor = TableExtractor()
        tables = extractor.extract([region])

        assert len(tables) == 1
        table = tables[0]
        assert len(table.headers) == 3
        assert len(table.rows) >= 1

    def test_no_table_for_single_word(self):
        region = DocumentRegion(
            region_type=RegionType.TABLE,
            bbox=BoundingBox(x=50, y=100, width=100, height=20),
            words=[_w("Only", 50, 100)],
            confidence=0.5,
        )
        extractor = TableExtractor()
        tables = extractor.extract([region])
        assert len(tables) == 0

    def test_ignores_non_table_regions(self):
        region = DocumentRegion(
            region_type=RegionType.HEADER,
            bbox=BoundingBox(x=50, y=10, width=200, height=30),
            words=[_w("Title", 50, 10)],
        )
        extractor = TableExtractor()
        tables = extractor.extract([region])
        assert tables == []


class TestLineItemExtractor:
    def test_extract_from_region(self):
        words = [
            _w("Widget", 50, 200),
            _w("Pack", 120, 200),
            _w("10", 400, 200),
            _w("$25.00", 500, 200),
            _w("$250.00", 650, 200),
        ]
        region = DocumentRegion(
            region_type=RegionType.LINE_ITEM,
            bbox=BoundingBox(x=50, y=195, width=680, height=25),
            words=words,
            confidence=0.8,
        )

        extractor = LineItemExtractor()
        items = extractor.extract([region], words)

        assert len(items) >= 1
        assert items[0].description  # Should have some description

    def test_fallback_extraction(self):
        """When no LINE_ITEM regions, should scan all words."""
        words = [
            _w("Service", 50, 300),
            _w("A", 120, 300),
            _w("$100.00", 500, 300),
        ]
        extractor = LineItemExtractor()
        items = extractor.extract([], words)

        assert len(items) >= 1


class TestMetadataExtractor:
    def test_extract_date(self):
        words = [_w("01/15/2024", 100, 60, w=100)]
        extractor = MetadataExtractor()
        fields = extractor.extract([], words, [])

        assert "date" in fields
        assert fields["date"].value == "2024-01-15"

    def test_extract_total(self):
        words = [_w("$1,234.56", 100, 90, w=100)]
        extractor = MetadataExtractor()
        fields = extractor.extract([], words, [])

        assert "total" in fields
        assert fields["total"].value == 1234.56

    def test_extract_vendor_from_header(self):
        header_words = [
            _w("ACME", 50, 20),
            _w("Corp", 120, 20),
        ]
        header = DocumentRegion(
            region_type=RegionType.HEADER,
            bbox=BoundingBox(x=50, y=15, width=130, height=25),
            words=header_words,
            confidence=0.9,
        )
        extractor = MetadataExtractor()
        fields = extractor.extract([header], header_words, [])

        assert "vendor_name" in fields
        assert "ACME" in str(fields["vendor_name"].value)


class TestStructuredExtractor:
    def test_detect_invoice_type(self):
        assert (
            StructuredExtractor.detect_document_type("Invoice Number: 123") == DocumentType.INVOICE
        )

    def test_detect_receipt_type(self):
        assert (
            StructuredExtractor.detect_document_type("Receipt Transaction Sale")
            == DocumentType.RECEIPT
        )

    def test_detect_form_type(self):
        assert (
            StructuredExtractor.detect_document_type("Please fill in the blanks")
            == DocumentType.FORM
        )

    def test_full_extraction(self, sample_ocr_result, sample_regions):
        extractor = StructuredExtractor()
        result = extractor.extract(sample_ocr_result, sample_regions, DocumentType.INVOICE)

        assert result.document_type == DocumentType.INVOICE
        # Should have extracted some fields or KV pairs
        assert len(result.fields) > 0 or len(result.key_value_pairs) > 0
