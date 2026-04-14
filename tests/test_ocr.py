"""Tests for the OCR engine (mocked Tesseract output)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from doc_intelligence.config import OCRConfig
from doc_intelligence.ocr.engine import OCREngine

MOCK_TESSERACT_DATA = {
    "text": ["Invoice", "Number:", "INV-001", "", "Total:", "$500.00", ""],
    "conf": [95, 92, 88, -1, 96, 90, -1],
    "left": [50, 130, 220, 0, 50, 120, 0],
    "top": [30, 30, 30, 0, 80, 80, 0],
    "width": [75, 80, 100, 0, 55, 75, 0],
    "height": [20, 20, 20, 0, 20, 20, 0],
    "line_num": [1, 1, 1, 0, 2, 2, 0],
    "block_num": [1, 1, 1, 0, 1, 1, 0],
    "word_num": [1, 2, 3, 0, 1, 2, 0],
}


class TestOCREngine:
    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_extract_parses_words(self, mock_tess):
        mock_tess.image_to_data.return_value = MOCK_TESSERACT_DATA
        mock_tess.image_to_string.return_value = "Invoice Number: INV-001\nTotal: $500.00"
        mock_tess.Output.DICT = "dict"

        engine = OCREngine()
        pil_img = Image.new("RGB", (400, 200), "white")
        result = engine.extract(pil_img)

        assert len(result.words) == 5  # excludes empty and conf < 0
        assert result.words[0].text == "Invoice"
        assert result.words[0].confidence == 0.95
        assert result.raw_text == "Invoice Number: INV-001\nTotal: $500.00"
        assert result.image_width == 400
        assert result.image_height == 200

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_extract_respects_min_confidence(self, mock_tess):
        mock_tess.image_to_data.return_value = MOCK_TESSERACT_DATA
        mock_tess.image_to_string.return_value = ""
        mock_tess.Output.DICT = "dict"

        config = OCRConfig(min_confidence=0.93)
        engine = OCREngine(config)
        pil_img = Image.new("RGB", (400, 200), "white")
        result = engine.extract(pil_img)

        # Only words with conf >= 93 (i.e., 0.93): Invoice(95), Total(96)
        assert all(w.confidence >= 0.93 for w in result.words)

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_extract_bounding_boxes(self, mock_tess):
        mock_tess.image_to_data.return_value = MOCK_TESSERACT_DATA
        mock_tess.image_to_string.return_value = ""
        mock_tess.Output.DICT = "dict"

        engine = OCREngine()
        result = engine.extract(Image.new("RGB", (400, 200)))

        first_word = result.words[0]
        assert first_word.bbox.x == 50
        assert first_word.bbox.y == 30
        assert first_word.bbox.width == 75
        assert first_word.bbox.height == 20

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_extract_from_numpy(self, mock_tess):
        mock_tess.image_to_data.return_value = MOCK_TESSERACT_DATA
        mock_tess.image_to_string.return_value = "text"
        mock_tess.Output.DICT = "dict"

        engine = OCREngine()
        arr = np.ones((200, 400, 3), dtype=np.uint8) * 255
        result = engine.extract(arr)

        assert len(result.words) > 0

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_get_version(self, mock_tess):
        mock_version = MagicMock()
        mock_version.vstring = "5.3.1"
        mock_tess.get_tesseract_version.return_value = mock_version

        engine = OCREngine()
        assert engine.get_version() == "5.3.1"

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_get_version_fallback(self, mock_tess):
        mock_tess.get_tesseract_version.side_effect = Exception("not found")
        engine = OCREngine()
        assert engine.get_version() == "unknown"
