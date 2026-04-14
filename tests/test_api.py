"""Tests for FastAPI endpoints."""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from doc_intelligence.models import (
    DocumentType,
    ExtractedField,
    ExtractionResult,
    ProcessingMetadata,
)


@pytest.fixture
def client():
    """Create a test client with mocked pipeline."""
    from fastapi.testclient import TestClient

    from doc_intelligence.api.app import create_app

    app = create_app()
    return TestClient(app)


@pytest.fixture
def sample_png_bytes() -> bytes:
    """Create a minimal PNG file in memory."""
    img = Image.new("RGB", (100, 50), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestHealthEndpoint:
    @patch("doc_intelligence.api.routes.OCREngine")
    def test_health(self, mock_engine_cls, client):
        mock_engine = MagicMock()
        mock_engine.get_version.return_value = "5.3.0"
        mock_engine_cls.return_value = mock_engine

        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"


class TestExtractEndpoint:
    @patch("doc_intelligence.api.routes.get_pipeline")
    def test_extract_success(self, mock_get_pipeline, client, sample_png_bytes):
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = ExtractionResult(
            document_type=DocumentType.INVOICE,
            fields={"total": ExtractedField(name="total", value=100.0, confidence=0.9)},
            metadata=ProcessingMetadata(processing_time_seconds=0.5),
        )
        mock_get_pipeline.return_value = mock_pipeline

        resp = client.post(
            "/extract",
            files={"file": ("test.png", sample_png_bytes, "image/png")},
            data={"document_type": "auto"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert data["document_type"] == "invoice"

    def test_extract_bad_file_type(self, client):
        resp = client.post(
            "/extract",
            files={"file": ("test.exe", b"binary", "application/octet-stream")},
            data={"document_type": "auto"},
        )
        assert resp.status_code == 400

    @patch("doc_intelligence.api.routes.get_pipeline")
    def test_extract_with_doc_type(self, mock_get_pipeline, client, sample_png_bytes):
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = ExtractionResult(
            document_type=DocumentType.RECEIPT,
            metadata=ProcessingMetadata(),
        )
        mock_get_pipeline.return_value = mock_pipeline

        resp = client.post(
            "/extract",
            files={"file": ("receipt.jpg", sample_png_bytes, "image/jpeg")},
            data={"document_type": "receipt"},
        )
        assert resp.status_code == 200


class TestBatchEndpoint:
    @patch("doc_intelligence.api.routes.get_pipeline")
    def test_batch_submit(self, mock_get_pipeline, client, sample_png_bytes):
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = ExtractionResult(
            document_type=DocumentType.INVOICE,
            metadata=ProcessingMetadata(),
        )
        mock_get_pipeline.return_value = mock_pipeline

        resp = client.post(
            "/extract/batch",
            files=[
                ("files", ("doc1.png", sample_png_bytes, "image/png")),
                ("files", ("doc2.png", sample_png_bytes, "image/png")),
            ],
            data={"document_type": "auto"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "job_id" in data
        assert data["file_count"] == 2

    def test_batch_no_files(self, client):
        resp = client.post(
            "/extract/batch",
            files=[],
            data={"document_type": "auto"},
        )
        # FastAPI will return 422 for missing required field
        assert resp.status_code in (400, 422)


class TestJobStatusEndpoint:
    def test_job_not_found(self, client):
        resp = client.get("/jobs/nonexistent-id")
        assert resp.status_code == 404
