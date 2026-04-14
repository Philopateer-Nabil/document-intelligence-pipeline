"""Main structured extraction orchestrator combining all sub-extractors."""

from __future__ import annotations

import re

import structlog

from doc_intelligence.config import ExtractionConfig
from doc_intelligence.extraction.key_value import KeyValueExtractor
from doc_intelligence.extraction.line_items import LineItemExtractor
from doc_intelligence.extraction.metadata import MetadataExtractor
from doc_intelligence.extraction.table import TableExtractor
from doc_intelligence.models import (
    DocumentRegion,
    DocumentType,
    ExtractionResult,
    OCRResult,
    ProcessingMetadata,
)

logger = structlog.get_logger()

# Keywords for document type auto-detection
INVOICE_KEYWORDS = {"invoice", "inv", "bill", "purchase order", "po"}
RECEIPT_KEYWORDS = {"receipt", "transaction", "sale", "register", "cashier", "change due"}


class StructuredExtractor:
    """Orchestrate extraction: key-value pairs, tables, line items, and metadata."""

    def __init__(self, config: ExtractionConfig | None = None):
        self.config = config or ExtractionConfig()
        self.kv_extractor = KeyValueExtractor(self.config)
        self.table_extractor = TableExtractor()
        self.line_item_extractor = LineItemExtractor()
        self.metadata_extractor = MetadataExtractor(self.config)

    def extract(
        self,
        ocr_result: OCRResult,
        regions: list[DocumentRegion],
        document_type: DocumentType | None = None,
    ) -> ExtractionResult:
        """Run all extractors and produce a unified ExtractionResult."""
        logger.info("extraction.start")

        # Auto-detect document type if not specified
        if document_type is None:
            document_type = self.detect_document_type(ocr_result.raw_text)
        logger.info("extraction.document_type", doc_type=document_type.value)

        # Run extractors
        kv_pairs = self.kv_extractor.extract(regions, ocr_result.words)
        tables = self.table_extractor.extract(regions)
        line_items = self.line_item_extractor.extract(regions, ocr_result.words)
        fields = self.metadata_extractor.extract(regions, ocr_result.words, kv_pairs)

        # Filter by confidence threshold
        threshold = self.config.confidence_threshold
        kv_pairs = [kv for kv in kv_pairs if kv.confidence >= threshold]
        line_items = [li for li in line_items if li.confidence >= threshold]

        result = ExtractionResult(
            document_type=document_type,
            fields=fields,
            tables=tables,
            line_items=line_items,
            key_value_pairs=kv_pairs,
            raw_text=ocr_result.raw_text,
            metadata=ProcessingMetadata(),
        )

        logger.info(
            "extraction.complete",
            fields=len(fields),
            tables=len(tables),
            line_items=len(line_items),
            kv_pairs=len(kv_pairs),
        )
        return result

    @staticmethod
    def detect_document_type(text: str) -> DocumentType:
        """Auto-detect document type from text content."""
        text_lower = text.lower()
        words = set(re.findall(r"\w+", text_lower))

        invoice_score = len(words & INVOICE_KEYWORDS)
        receipt_score = len(words & RECEIPT_KEYWORDS)

        if invoice_score > receipt_score:
            return DocumentType.INVOICE
        if receipt_score > 0:
            return DocumentType.RECEIPT
        return DocumentType.FORM
