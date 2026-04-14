"""Tests for validation rules."""

from __future__ import annotations

from doc_intelligence.config import ValidationConfig
from doc_intelligence.models import (
    DocumentType,
    ExtractedField,
    ExtractionResult,
    LineItem,
    ProcessingMetadata,
)
from doc_intelligence.validation.validator import Validator


class TestValidator:
    def test_check_required_fields_invoice(self):
        """Invoice missing required fields should produce warnings."""
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            fields={},
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        missing_fields = [i.field for i in issues if "not found" in i.message]
        assert "date" in missing_fields
        assert "total" in missing_fields

    def test_check_required_fields_pass(self):
        """Invoice with all required fields should not produce missing-field warnings."""
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            fields={
                "date": ExtractedField(name="date", value="2024-01-15", confidence=0.9),
                "total": ExtractedField(name="total", value=100.0, confidence=0.9),
                "vendor_name": ExtractedField(name="vendor_name", value="ACME", confidence=0.9),
            },
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        missing = [i for i in issues if "not found" in i.message]
        assert len(missing) == 0

    def test_check_totals_mismatch(self):
        """Line items that don't sum to subtotal should produce an error."""
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            fields={
                "subtotal": ExtractedField(name="subtotal", value=200.0, confidence=0.9),
                "date": ExtractedField(name="date", value="2024-01-15", confidence=0.9),
                "total": ExtractedField(name="total", value=200.0, confidence=0.9),
                "vendor_name": ExtractedField(name="vendor_name", value="X", confidence=0.9),
            },
            line_items=[
                LineItem(description="A", total=50.0, confidence=0.8),
                LineItem(description="B", total=75.0, confidence=0.8),
            ],
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        total_issues = [i for i in issues if i.field == "subtotal"]
        assert len(total_issues) >= 1
        assert total_issues[0].severity == "error"

    def test_check_totals_match(self, sample_extraction_result):
        """When totals match, no total-related errors should appear."""
        validator = Validator()
        issues = validator.validate(sample_extraction_result)
        total_errors = [i for i in issues if i.field == "subtotal" and i.severity == "error"]
        assert len(total_errors) == 0

    def test_check_line_item_arithmetic(self):
        """qty * price != total should produce a warning."""
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            fields={
                "date": ExtractedField(name="date", value="2024-01-15", confidence=0.9),
                "total": ExtractedField(name="total", value=100.0, confidence=0.9),
                "vendor_name": ExtractedField(name="vendor_name", value="X", confidence=0.9),
            },
            line_items=[
                LineItem(
                    description="Widget", quantity=5, unit_price=10.0, total=60.0, confidence=0.8
                ),
            ],
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        arith_issues = [i for i in issues if "line_item" in i.field]
        assert len(arith_issues) >= 1

    def test_check_invalid_date(self):
        """Unparseable date should produce a warning."""
        result = ExtractionResult(
            document_type=DocumentType.FORM,
            fields={
                "date": ExtractedField(name="date", value="not-a-date", confidence=0.5),
            },
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        date_issues = [i for i in issues if i.field == "date" and "parsed" in i.message]
        assert len(date_issues) >= 1

    def test_check_valid_date(self):
        """Valid ISO date should not produce a warning."""
        result = ExtractionResult(
            document_type=DocumentType.FORM,
            fields={
                "date": ExtractedField(name="date", value="2024-01-15", confidence=0.9),
            },
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        date_issues = [i for i in issues if i.field == "date" and "parsed" in i.message]
        assert len(date_issues) == 0

    def test_low_confidence_warning(self):
        """Low-confidence fields should be flagged."""
        result = ExtractionResult(
            document_type=DocumentType.FORM,
            fields={
                "name": ExtractedField(name="name", value="John", confidence=0.2),
            },
            metadata=ProcessingMetadata(),
        )
        validator = Validator()
        issues = validator.validate(result)

        conf_issues = [i for i in issues if "confidence" in i.message.lower()]
        assert len(conf_issues) >= 1

    def test_disabled_checks(self):
        """All checks disabled should produce no issues (except confidence)."""
        config = ValidationConfig(
            check_totals=False,
            check_dates=False,
            check_required_fields=False,
        )
        result = ExtractionResult(
            document_type=DocumentType.INVOICE,
            fields={},
            metadata=ProcessingMetadata(),
        )
        validator = Validator(config)
        issues = validator.validate(result)

        # Only confidence checks should remain
        non_conf = [i for i in issues if "confidence" not in i.message.lower()]
        assert len(non_conf) == 0
