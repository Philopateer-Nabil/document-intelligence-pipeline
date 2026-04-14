"""End-to-end pipeline tests."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image, ImageDraw, ImageFont

from doc_intelligence.models import DocumentType


def _create_test_document(path: Path) -> None:
    """Create a simple invoice-like image for testing."""
    img = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()

    draw.text((50, 30), "ACME Corporation", fill="black", font=font)
    draw.text((50, 70), "Invoice Number: INV-TEST-001", fill="black", font=font)
    draw.text((50, 100), "Date: 01/15/2024", fill="black", font=font)
    draw.text((50, 140), "Total: $500.00", fill="black", font=font)
    img.save(str(path))


class TestPipelineEndToEnd:
    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_process_single_document(self, mock_tess, settings):
        """Process a single image through the full pipeline."""
        mock_tess.image_to_data.return_value = {
            "text": [
                "ACME",
                "Corporation",
                "Invoice",
                "Number:",
                "INV-TEST-001",
                "Date:",
                "01/15/2024",
                "Total:",
                "$500.00",
                "",
            ],
            "conf": [95, 93, 94, 92, 90, 96, 91, 95, 88, -1],
            "left": [50, 120, 50, 120, 220, 50, 100, 50, 110, 0],
            "top": [30, 30, 70, 70, 70, 100, 100, 140, 140, 0],
            "width": [60, 100, 65, 70, 120, 45, 95, 50, 80, 0],
            "height": [20, 20, 20, 20, 20, 20, 20, 20, 20, 0],
            "line_num": [1, 1, 2, 2, 2, 3, 3, 4, 4, 0],
            "block_num": [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            "word_num": [1, 2, 1, 2, 3, 1, 2, 1, 2, 0],
        }
        mock_tess.image_to_string.return_value = (
            "ACME Corporation\nInvoice Number: INV-TEST-001\nDate: 01/15/2024\nTotal: $500.00"
        )
        mock_tess.Output.DICT = "dict"
        mock_version = MagicMock()
        mock_version.vstring = "5.3.0"
        mock_tess.get_tesseract_version.return_value = mock_version

        from doc_intelligence.pipeline import Pipeline

        pipeline = Pipeline(settings)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            _create_test_document(Path(f.name))
            result = pipeline.process(f.name, DocumentType.INVOICE)

        assert result.document_type == DocumentType.INVOICE
        assert result.raw_text  # Should have some extracted text
        assert result.metadata.processing_time_seconds > 0
        assert result.metadata.ocr_engine == "tesseract"
        assert result.metadata.num_pages == 1

        # Should have extracted some fields or KV pairs
        has_content = len(result.fields) > 0 or len(result.key_value_pairs) > 0
        assert has_content, "Pipeline should extract at least some content"

    def test_unsupported_file(self, settings):
        """Should raise ValueError for unsupported file types."""
        from doc_intelligence.pipeline import Pipeline

        pipeline = Pipeline(settings)

        with tempfile.NamedTemporaryFile(suffix=".docx", delete=False) as f:
            f.write(b"fake docx content")
            with pytest.raises(ValueError, match="Unsupported"):
                pipeline.process(f.name)

    def test_nonexistent_file(self, settings):
        """Should raise FileNotFoundError."""
        from doc_intelligence.pipeline import Pipeline

        pipeline = Pipeline(settings)
        with pytest.raises(FileNotFoundError):
            pipeline.process("/nonexistent/file.png")

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_batch_processing(self, mock_tess, settings, tmp_path):
        """Process multiple documents in batch mode."""
        mock_tess.image_to_data.return_value = {
            "text": ["Test", "document", ""],
            "conf": [90, 85, -1],
            "left": [50, 120, 0],
            "top": [30, 30, 0],
            "width": [50, 80, 0],
            "height": [20, 20, 0],
            "line_num": [1, 1, 0],
            "block_num": [1, 1, 0],
            "word_num": [1, 2, 0],
        }
        mock_tess.image_to_string.return_value = "Test document"
        mock_tess.Output.DICT = "dict"
        mock_version = MagicMock()
        mock_version.vstring = "5.3.0"
        mock_tess.get_tesseract_version.return_value = mock_version

        # Create test documents
        for i in range(3):
            _create_test_document(tmp_path / f"doc_{i}.png")

        from doc_intelligence.pipeline import Pipeline

        pipeline = Pipeline(settings)
        output_dir = tmp_path / "output"
        results = pipeline.process_batch(tmp_path, output_dir)

        assert len(results) == 3
        assert all(r["status"] == "success" for r in results)
        assert output_dir.exists()
        assert len(list(output_dir.glob("*.json"))) == 3

    @patch("doc_intelligence.ocr.engine.pytesseract")
    def test_skip_stages(self, mock_tess, settings):
        """Pipeline should work with stages skipped."""
        mock_tess.image_to_data.return_value = {
            "text": ["Hello", ""],
            "conf": [90, -1],
            "left": [50, 0],
            "top": [30, 0],
            "width": [50, 0],
            "height": [20, 0],
            "line_num": [1, 0],
            "block_num": [1, 0],
            "word_num": [1, 0],
        }
        mock_tess.image_to_string.return_value = "Hello"
        mock_tess.Output.DICT = "dict"
        mock_version = MagicMock()
        mock_version.vstring = "5.3.0"
        mock_tess.get_tesseract_version.return_value = mock_version

        from doc_intelligence.pipeline import Pipeline

        pipeline = Pipeline(
            settings,
            skip_preprocessing=True,
            skip_layout=True,
            skip_validation=True,
        )

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            _create_test_document(Path(f.name))
            result = pipeline.process(f.name)

        assert result.raw_text  # OCR still runs
