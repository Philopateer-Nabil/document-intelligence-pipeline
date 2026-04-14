"""Tests for layout detection modules."""

from __future__ import annotations

import numpy as np

from doc_intelligence.layout.rules import RuleBasedDetector
from doc_intelligence.models import (
    BoundingBox,
    OCRResult,
    OCRWord,
    RegionType,
)


def _make_word(
    text: str, x: float, y: float, w: float = 60, h: float = 18, conf: float = 0.9
) -> OCRWord:
    return OCRWord(
        text=text,
        bbox=BoundingBox(x=x, y=y, width=w, height=h),
        confidence=conf,
        line_num=0,
        block_num=0,
    )


class TestRuleBasedDetector:
    def test_detect_header(self):
        """Words in the top 15% should be classified as header."""
        words = [
            _make_word("ACME", 50, 20),
            _make_word("Corp", 120, 20),
            _make_word("Some", 50, 500),
            _make_word("text", 120, 500),
        ]
        ocr = OCRResult(words=words, image_width=800, image_height=1000)
        image = np.ones((1000, 800, 3), dtype=np.uint8) * 255

        detector = RuleBasedDetector()
        regions = detector.detect(image, ocr)

        header_regions = [r for r in regions if r.region_type == RegionType.HEADER]
        assert len(header_regions) >= 1
        header_words = header_regions[0].words
        assert any(w.text == "ACME" for w in header_words)

    def test_detect_footer(self):
        """Words in the bottom 10% should be classified as footer."""
        words = [
            _make_word("Main", 50, 200),
            _make_word("content", 120, 200),
            _make_word("Page", 50, 950),
            _make_word("1", 110, 950),
        ]
        ocr = OCRResult(words=words, image_width=800, image_height=1000)
        image = np.ones((1000, 800, 3), dtype=np.uint8) * 255

        detector = RuleBasedDetector()
        regions = detector.detect(image, ocr)

        footer_regions = [r for r in regions if r.region_type == RegionType.FOOTER]
        assert len(footer_regions) >= 1

    def test_detect_key_value(self):
        """Words with colon patterns should be detected as key-value pairs."""
        words = [
            _make_word("Date:", 50, 300, w=50),
            _make_word("01/15/2024", 110, 300, w=100),
            _make_word("Total:", 50, 330, w=55),
            _make_word("$500.00", 115, 330, w=70),
        ]
        ocr = OCRResult(words=words, image_width=800, image_height=1000)
        image = np.ones((1000, 800, 3), dtype=np.uint8) * 255

        detector = RuleBasedDetector()
        regions = detector.detect(image, ocr)

        kv_regions = [r for r in regions if r.region_type == RegionType.KEY_VALUE]
        assert len(kv_regions) >= 1

    def test_detect_empty_words(self):
        """Should return empty list for no words."""
        ocr = OCRResult(words=[], image_width=800, image_height=600)
        image = np.ones((600, 800, 3), dtype=np.uint8) * 255

        detector = RuleBasedDetector()
        regions = detector.detect(image, ocr)
        assert regions == []

    def test_group_into_lines(self):
        """Words at similar y-coordinates should be grouped into lines."""
        words = [
            _make_word("Hello", 50, 100),
            _make_word("World", 120, 102),  # same line (y diff < 10)
            _make_word("New", 50, 200),
            _make_word("Line", 100, 201),
        ]

        lines = RuleBasedDetector._group_into_lines(words)
        assert len(lines) == 2
        assert len(lines[0]) == 2
        assert len(lines[1]) == 2

    def test_line_items_detection(self):
        """Lines with amounts in the middle of the page should be detected as line items."""
        words = [
            # Line item rows with amounts
            _make_word("Widget", 50, 400),
            _make_word("A", 120, 400),
            _make_word("$25.00", 500, 400),
            _make_word("Widget", 50, 430),
            _make_word("B", 120, 430),
            _make_word("$35.00", 500, 430),
            _make_word("Widget", 50, 460),
            _make_word("C", 120, 460),
            _make_word("$15.00", 500, 460),
        ]
        ocr = OCRResult(words=words, image_width=800, image_height=1000)
        image = np.ones((1000, 800, 3), dtype=np.uint8) * 255

        detector = RuleBasedDetector()
        regions = detector.detect(image, ocr)

        li_regions = [r for r in regions if r.region_type == RegionType.LINE_ITEM]
        assert len(li_regions) >= 1
