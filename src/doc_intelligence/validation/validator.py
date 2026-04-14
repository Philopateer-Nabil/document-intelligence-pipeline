"""Validation rules for extracted document data."""

from __future__ import annotations

from datetime import datetime

import structlog

from doc_intelligence.config import ValidationConfig
from doc_intelligence.models import (
    DocumentType,
    ExtractionResult,
    ValidationIssue,
)

logger = structlog.get_logger()

REQUIRED_FIELDS: dict[DocumentType, list[str]] = {
    DocumentType.INVOICE: ["date", "total", "vendor_name"],
    DocumentType.RECEIPT: ["date", "total"],
    DocumentType.FORM: [],
}


class Validator:
    """Validate extracted data for consistency and completeness."""

    def __init__(self, config: ValidationConfig | None = None):
        self.config = config or ValidationConfig()

    def validate(self, result: ExtractionResult) -> list[ValidationIssue]:
        """Run all enabled validation rules on the extraction result."""
        logger.info("validation.start", doc_type=result.document_type.value)
        issues: list[ValidationIssue] = []

        if self.config.check_required_fields:
            issues.extend(self._check_required_fields(result))

        if self.config.check_totals:
            issues.extend(self._check_totals(result))

        if self.config.check_dates:
            issues.extend(self._check_dates(result))

        issues.extend(self._check_confidence(result))

        logger.info(
            "validation.complete",
            errors=sum(1 for i in issues if i.severity == "error"),
            warnings=sum(1 for i in issues if i.severity == "warning"),
        )
        return issues

    def _check_required_fields(self, result: ExtractionResult) -> list[ValidationIssue]:
        """Check that required fields are present for the document type."""
        issues: list[ValidationIssue] = []
        required = REQUIRED_FIELDS.get(result.document_type, [])

        for field_name in required:
            if field_name not in result.fields:
                # Also check key-value pairs
                kv_match = any(
                    kv.key.lower().replace(" ", "_") == field_name for kv in result.key_value_pairs
                )
                if not kv_match:
                    issues.append(
                        ValidationIssue(
                            field=field_name,
                            message=f"Required field '{field_name}' not found",
                            severity="warning",
                        )
                    )

        return issues

    def _check_totals(self, result: ExtractionResult) -> list[ValidationIssue]:
        """Verify that line item totals sum to subtotal/total."""
        issues: list[ValidationIssue] = []

        if not result.line_items:
            return issues

        # Sum line item totals
        line_sum = 0.0
        has_totals = False
        for item in result.line_items:
            if item.total is not None:
                line_sum += item.total
                has_totals = True

        if not has_totals:
            return issues

        # Compare against subtotal
        subtotal_field = result.fields.get("subtotal")
        if subtotal_field and isinstance(subtotal_field.value, (int, float)):
            expected = float(subtotal_field.value)
            if abs(line_sum - expected) > 0.02:
                issues.append(
                    ValidationIssue(
                        field="subtotal",
                        message=(
                            f"Line item sum ({line_sum:.2f}) does not match "
                            f"subtotal ({expected:.2f})"
                        ),
                        severity="error",
                    )
                )

        # Compare against total (allowing for tax)
        total_field = result.fields.get("total")
        if total_field and isinstance(total_field.value, (int, float)):
            expected_total = float(total_field.value)
            tax_field = result.fields.get("tax")
            tax_amount = 0.0
            if tax_field and isinstance(tax_field.value, (int, float)):
                tax_amount = float(tax_field.value)

            expected_sum = line_sum + tax_amount
            if abs(expected_sum - expected_total) > 0.02 and abs(line_sum - expected_total) > 0.02:
                issues.append(
                    ValidationIssue(
                        field="total",
                        message=(
                            f"Line items + tax ({expected_sum:.2f}) does not match "
                            f"total ({expected_total:.2f})"
                        ),
                        severity="warning",
                    )
                )

        # Check individual line items: qty * unit_price == total
        for i, item in enumerate(result.line_items):
            if (
                item.quantity is not None
                and item.unit_price is not None
                and item.total is not None
            ):
                expected = item.quantity * item.unit_price
                if abs(expected - item.total) > 0.02:
                    issues.append(
                        ValidationIssue(
                            field=f"line_item_{i}",
                            message=(
                                f"Line item '{item.description}': "
                                f"qty ({item.quantity}) × price ({item.unit_price}) = "
                                f"{expected:.2f}, but total is {item.total:.2f}"
                            ),
                            severity="warning",
                        )
                    )

        return issues

    def _check_dates(self, result: ExtractionResult) -> list[ValidationIssue]:
        """Validate that date fields are parseable."""
        issues: list[ValidationIssue] = []
        date_fields = ["date", "invoice_date", "due_date", "order_date"]

        for field_name in date_fields:
            field = result.fields.get(field_name)
            if field is None or field.value is None:
                continue

            date_str = str(field.value)
            parsed = False
            for fmt in self.config.date_formats:
                try:
                    datetime.strptime(date_str, fmt)
                    parsed = True
                    break
                except ValueError:
                    continue

            # Also try ISO format
            if not parsed:
                try:
                    datetime.fromisoformat(date_str)
                    parsed = True
                except ValueError:
                    pass

            if not parsed:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        message=f"Date '{date_str}' could not be parsed as a valid date",
                        severity="warning",
                    )
                )

        return issues

    @staticmethod
    def _check_confidence(result: ExtractionResult) -> list[ValidationIssue]:
        """Flag low-confidence extractions."""
        issues: list[ValidationIssue] = []
        low_threshold = 0.4

        for name, field in result.fields.items():
            if field.confidence < low_threshold:
                issues.append(
                    ValidationIssue(
                        field=name,
                        message=f"Low confidence ({field.confidence:.2f}) for field '{name}'",
                        severity="warning",
                    )
                )

        return issues
