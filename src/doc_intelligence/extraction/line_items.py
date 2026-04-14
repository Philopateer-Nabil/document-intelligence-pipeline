"""Line item extraction from invoices and receipts."""

from __future__ import annotations

import re

import structlog

from doc_intelligence.models import (
    DocumentRegion,
    LineItem,
    OCRWord,
    RegionType,
)

logger = structlog.get_logger()

AMOUNT_RE = re.compile(r"\$?\s?(\d{1,3}(?:,\d{3})*(?:\.\d{2}))")
QTY_RE = re.compile(r"^(\d+(?:\.\d+)?)$")


class LineItemExtractor:
    """Extract individual line items from line-item regions or full text."""

    def extract(
        self,
        regions: list[DocumentRegion],
        all_words: list[OCRWord],
    ) -> list[LineItem]:
        """Extract line items from LINE_ITEM regions."""
        logger.info("extraction.line_items.start")

        line_item_regions = [r for r in regions if r.region_type == RegionType.LINE_ITEM]

        items: list[LineItem] = []
        for region in line_item_regions:
            items.extend(self._extract_from_region(region))

        # Fallback: scan all words if no line-item regions found
        if not items and all_words:
            items = self._extract_from_words(all_words)

        logger.info("extraction.line_items.complete", count=len(items))
        return items

    def _extract_from_region(self, region: DocumentRegion) -> list[LineItem]:
        """Extract line items from a single region by grouping into rows."""
        lines = self._group_into_lines(region.words)
        items: list[LineItem] = []

        for line_words in lines:
            item = self._parse_line(line_words)
            if item:
                items.append(item)

        return items

    def _extract_from_words(self, words: list[OCRWord]) -> list[LineItem]:
        """Fallback extraction: scan all words for line-item patterns."""
        lines = self._group_into_lines(words)
        items: list[LineItem] = []

        for line_words in lines:
            line_text = " ".join(w.text for w in line_words)
            amounts = AMOUNT_RE.findall(line_text)
            if amounts and len(line_words) >= 2:
                item = self._parse_line(line_words)
                if item:
                    items.append(item)

        return items

    def _parse_line(self, words: list[OCRWord]) -> LineItem | None:
        """Parse a row of words into a LineItem."""
        if not words:
            return None

        words = sorted(words, key=lambda w: w.bbox.x)

        # Classify each word: description, quantity, or amount
        desc_parts: list[str] = []
        numbers: list[float] = []
        confidences: list[float] = []

        for w in words:
            confidences.append(w.confidence)
            clean = w.text.replace("$", "").replace(",", "").strip()

            amount_match = AMOUNT_RE.match(w.text)
            qty_match = QTY_RE.match(clean)

            if amount_match:
                try:
                    numbers.append(float(amount_match.group(1).replace(",", "")))
                except ValueError:
                    desc_parts.append(w.text)
            elif qty_match:
                try:
                    numbers.append(float(clean))
                except ValueError:
                    desc_parts.append(w.text)
            else:
                desc_parts.append(w.text)

        description = " ".join(desc_parts).strip()
        if not description and not numbers:
            return None

        # Heuristic assignment: last number is total, second-to-last is unit price, etc.
        quantity = None
        unit_price = None
        total = None

        if len(numbers) >= 3:
            quantity = numbers[0]
            unit_price = numbers[1]
            total = numbers[2]
        elif len(numbers) == 2:
            quantity = numbers[0]
            total = numbers[1]
        elif len(numbers) == 1:
            total = numbers[0]

        avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

        return LineItem(
            description=description,
            quantity=quantity,
            unit_price=unit_price,
            total=total,
            confidence=avg_conf,
        )

    @staticmethod
    def _group_into_lines(
        words: list[OCRWord],
        tolerance: float = 10.0,
    ) -> list[list[OCRWord]]:
        """Group words into lines by y-coordinate."""
        if not words:
            return []

        sorted_words = sorted(words, key=lambda w: (w.bbox.y, w.bbox.x))
        lines: list[list[OCRWord]] = [[sorted_words[0]]]

        for word in sorted_words[1:]:
            last_line = lines[-1]
            avg_y = sum(w.bbox.center[1] for w in last_line) / len(last_line)
            if abs(word.bbox.center[1] - avg_y) < tolerance:
                last_line.append(word)
            else:
                lines.append([word])

        return lines
