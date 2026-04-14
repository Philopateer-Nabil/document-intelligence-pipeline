"""Rule-based layout detection using spatial heuristics and regex patterns."""

from __future__ import annotations

import re

import cv2
import numpy as np
import structlog

from doc_intelligence.config import LayoutConfig
from doc_intelligence.layout.detector import LayoutDetectorBase
from doc_intelligence.models import (
    BoundingBox,
    DocumentRegion,
    OCRResult,
    OCRWord,
    RegionType,
)

logger = structlog.get_logger()

# Regex patterns for common document fields
DATE_PATTERN = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
AMOUNT_PATTERN = re.compile(r"\$?\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})\b")
KV_LABEL_PATTERN = re.compile(
    r"^(.*?(?:number|no|#|date|total|subtotal|tax|amount|due|from|to|bill|ship"
    r"|invoice|receipt|order|phone|email|fax|account|payment|method|terms"
    r"|vendor|customer|description|qty|quantity|price|unit|item))\s*:?\s*$",
    re.IGNORECASE,
)


class RuleBasedDetector(LayoutDetectorBase):
    """Detect document regions using spatial clustering, line detection, and regex."""

    def __init__(self, config: LayoutConfig | None = None):
        self.config = config or LayoutConfig()

    def detect(
        self,
        image: np.ndarray,
        ocr_result: OCRResult,
    ) -> list[DocumentRegion]:
        """Detect regions by combining spatial, structural, and textual heuristics."""
        logger.info("layout.rules.detect.start", word_count=len(ocr_result.words))

        if not ocr_result.words:
            return []

        img_h = ocr_result.image_height or image.shape[0]

        regions: list[DocumentRegion] = []

        # 1. Detect header region (top portion of document)
        header = self._detect_header(ocr_result.words, img_h)
        if header:
            regions.append(header)

        # 2. Detect footer region (bottom portion)
        footer = self._detect_footer(ocr_result.words, img_h)
        if footer:
            regions.append(footer)

        # 3. Detect tables using line detection and grid analysis
        tables = self._detect_tables(image, ocr_result.words)
        regions.extend(tables)

        # 4. Detect key-value pairs
        kv_regions = self._detect_key_value_regions(ocr_result.words)
        regions.extend(kv_regions)

        # 5. Detect line-item regions
        line_item_regions = self._detect_line_items(ocr_result.words, img_h)
        regions.extend(line_item_regions)

        # 6. Assign remaining words to TEXT regions
        assigned_words = set()
        for r in regions:
            for w in r.words:
                assigned_words.add(id(w))

        unassigned = [w for w in ocr_result.words if id(w) not in assigned_words]
        if unassigned:
            text_regions = self._cluster_text_blocks(unassigned)
            regions.extend(text_regions)

        logger.info("layout.rules.detect.complete", region_count=len(regions))
        return regions

    def _detect_header(
        self,
        words: list[OCRWord],
        img_h: int,
    ) -> DocumentRegion | None:
        """Header: words in top 15% of the page."""
        threshold = img_h * 0.15
        header_words = [w for w in words if w.bbox.y < threshold]

        if not header_words:
            return None

        bbox = header_words[0].bbox
        for w in header_words[1:]:
            bbox = bbox.merge(w.bbox)

        avg_conf = sum(w.confidence for w in header_words) / len(header_words)
        return DocumentRegion(
            region_type=RegionType.HEADER,
            bbox=bbox,
            words=header_words,
            confidence=avg_conf,
            label="header",
        )

    def _detect_footer(
        self,
        words: list[OCRWord],
        img_h: int,
    ) -> DocumentRegion | None:
        """Footer: words in bottom 10% of the page."""
        threshold = img_h * 0.90
        footer_words = [w for w in words if w.bbox.y > threshold]

        if not footer_words:
            return None

        bbox = footer_words[0].bbox
        for w in footer_words[1:]:
            bbox = bbox.merge(w.bbox)

        avg_conf = sum(w.confidence for w in footer_words) / len(footer_words)
        return DocumentRegion(
            region_type=RegionType.FOOTER,
            bbox=bbox,
            words=footer_words,
            confidence=avg_conf,
            label="footer",
        )

    def _detect_tables(
        self,
        image: np.ndarray,
        words: list[OCRWord],
    ) -> list[DocumentRegion]:
        """Detect table regions using horizontal/vertical line detection."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        h, w = binary.shape

        # Detect horizontal lines
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 8, 40), 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)

        # Detect vertical lines
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 8, 40)))
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)

        # Combine lines to find grid intersections
        grid = cv2.add(h_lines, v_lines)
        contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        regions: list[DocumentRegion] = []

        for contour in contours:
            x, y, cw, ch = cv2.boundingRect(contour)
            # Filter by minimum size — table should span a meaningful area
            if cw < w * 0.15 or ch < h * 0.05:
                continue

            table_bbox = BoundingBox(x=float(x), y=float(y), width=float(cw), height=float(ch))
            table_words = [wd for wd in words if table_bbox.overlaps(wd.bbox)]

            if len(table_words) < 4:
                continue

            avg_conf = sum(wd.confidence for wd in table_words) / len(table_words)
            regions.append(
                DocumentRegion(
                    region_type=RegionType.TABLE,
                    bbox=table_bbox,
                    words=table_words,
                    confidence=avg_conf * 0.8,  # slight penalty for rule-based
                    label="table",
                )
            )

        return regions

    def _detect_key_value_regions(
        self,
        words: list[OCRWord],
    ) -> list[DocumentRegion]:
        """Detect key-value pairs by finding labels ending with ':' or matching patterns."""
        regions: list[DocumentRegion] = []
        used_indices: set[int] = set()

        for i, word in enumerate(words):
            if i in used_indices:
                continue

            text = word.text.rstrip()

            # Check for colon-terminated labels or known label patterns
            is_label = text.endswith(":") or bool(KV_LABEL_PATTERN.match(text))

            if not is_label:
                continue

            # Find the value: the nearest word(s) to the right or below
            label_words = [word]
            value_words: list[OCRWord] = []

            for j, other in enumerate(words):
                if j == i or j in used_indices:
                    continue

                dx = other.bbox.x - word.bbox.x2
                dy = abs(other.bbox.center[1] - word.bbox.center[1])

                # Same line, to the right, within reasonable distance
                if 0 < dx < 300 and dy < word.bbox.height * 0.8:
                    value_words.append(other)
                    used_indices.add(j)

            if not value_words:
                # Try below
                for j, other in enumerate(words):
                    if j == i or j in used_indices:
                        continue
                    dy = other.bbox.y - word.bbox.y2
                    dx_overlap = abs(other.bbox.x - word.bbox.x)
                    if 0 < dy < word.bbox.height * 2 and dx_overlap < word.bbox.width * 0.5:
                        value_words.append(other)
                        used_indices.add(j)
                        break

            if value_words:
                used_indices.add(i)
                all_words = label_words + value_words
                bbox = all_words[0].bbox
                for w in all_words[1:]:
                    bbox = bbox.merge(w.bbox)
                avg_conf = sum(w.confidence for w in all_words) / len(all_words)

                regions.append(
                    DocumentRegion(
                        region_type=RegionType.KEY_VALUE,
                        bbox=bbox,
                        words=all_words,
                        confidence=avg_conf * 0.85,
                        label="key_value",
                    )
                )

        return regions

    def _detect_line_items(
        self,
        words: list[OCRWord],
        img_h: int,
    ) -> list[DocumentRegion]:
        """Detect line item regions: repeated rows with amounts in the middle section."""
        # Group words into lines by y-coordinate
        lines = self._group_into_lines(words)

        # Look for consecutive lines that contain amounts
        item_lines: list[list[OCRWord]] = []
        for line_words in lines:
            line_text = " ".join(w.text for w in line_words)
            y_center = sum(w.bbox.center[1] for w in line_words) / len(line_words)

            # Line items are typically in the middle 60% of the page
            if y_center < img_h * 0.2 or y_center > img_h * 0.85:
                continue

            if AMOUNT_PATTERN.search(line_text) and len(line_words) >= 2:
                item_lines.append(line_words)

        if len(item_lines) < 2:
            return []

        all_words = [w for line in item_lines for w in line]
        bbox = all_words[0].bbox
        for w in all_words[1:]:
            bbox = bbox.merge(w.bbox)

        avg_conf = sum(w.confidence for w in all_words) / len(all_words)
        return [
            DocumentRegion(
                region_type=RegionType.LINE_ITEM,
                bbox=bbox,
                words=all_words,
                confidence=avg_conf * 0.75,
                label="line_item",
            )
        ]

    def _cluster_text_blocks(
        self,
        words: list[OCRWord],
    ) -> list[DocumentRegion]:
        """Group remaining words into text blocks by spatial proximity."""
        if not words:
            return []

        lines = self._group_into_lines(words)
        regions: list[DocumentRegion] = []

        for line_words in lines:
            bbox = line_words[0].bbox
            for w in line_words[1:]:
                bbox = bbox.merge(w.bbox)
            avg_conf = sum(w.confidence for w in line_words) / len(line_words)
            regions.append(
                DocumentRegion(
                    region_type=RegionType.TEXT,
                    bbox=bbox,
                    words=line_words,
                    confidence=avg_conf,
                    label="text",
                )
            )

        return regions

    @staticmethod
    def _group_into_lines(
        words: list[OCRWord],
        tolerance: float = 10.0,
    ) -> list[list[OCRWord]]:
        """Group words into lines based on y-coordinate proximity."""
        if not words:
            return []

        sorted_words = sorted(words, key=lambda w: (w.bbox.y, w.bbox.x))
        lines: list[list[OCRWord]] = [[sorted_words[0]]]

        for word in sorted_words[1:]:
            last_line = lines[-1]
            last_y = sum(w.bbox.center[1] for w in last_line) / len(last_line)
            if abs(word.bbox.center[1] - last_y) < tolerance:
                last_line.append(word)
            else:
                lines.append([word])

        # Sort words within each line by x-coordinate
        for line in lines:
            line.sort(key=lambda w: w.bbox.x)

        return lines
