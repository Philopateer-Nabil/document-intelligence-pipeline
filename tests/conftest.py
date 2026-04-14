"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from doc_intelligence.config import Settings
from doc_intelligence.models import (
    BoundingBox,
    DocumentRegion,
    DocumentType,
    ExtractedField,
    ExtractionResult,
    KeyValuePair,
    LineItem,
    OCRResult,
    OCRWord,
    ProcessingMetadata,
    RegionType,
)


@pytest.fixture
def sample_image() -> np.ndarray:
    """A simple 800x600 test image with text-like content."""
    img = np.ones((600, 800, 3), dtype=np.uint8) * 255
    # Draw some black rectangles to simulate text blocks
    img[50:70, 50:200] = 0
    img[50:70, 250:400] = 0
    img[100:120, 50:300] = 0
    img[150:170, 50:250] = 0
    return img


@pytest.fixture
def sample_image_gray() -> np.ndarray:
    """A simple grayscale test image."""
    img = np.ones((600, 800), dtype=np.uint8) * 255
    img[50:70, 50:200] = 0
    img[100:120, 50:300] = 0
    return img


@pytest.fixture
def sample_pil_image() -> Image.Image:
    """A PIL image with rendered text for OCR testing."""
    img = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    draw.text((50, 30), "Invoice Number: INV-2024-001", fill="black", font=font)
    draw.text((50, 60), "Date: 01/15/2024", fill="black", font=font)
    draw.text((50, 90), "Total: $1,234.56", fill="black", font=font)
    return img


@pytest.fixture
def sample_ocr_words() -> list[OCRWord]:
    """Pre-built OCR words simulating an invoice."""
    return [
        OCRWord(
            text="Invoice",
            bbox=BoundingBox(x=50, y=30, width=80, height=20),
            confidence=0.95,
            line_num=1,
            block_num=1,
        ),
        OCRWord(
            text="Number:",
            bbox=BoundingBox(x=135, y=30, width=75, height=20),
            confidence=0.93,
            line_num=1,
            block_num=1,
        ),
        OCRWord(
            text="INV-2024-001",
            bbox=BoundingBox(x=220, y=30, width=130, height=20),
            confidence=0.90,
            line_num=1,
            block_num=1,
        ),
        OCRWord(
            text="Date:",
            bbox=BoundingBox(x=50, y=60, width=50, height=20),
            confidence=0.97,
            line_num=2,
            block_num=1,
        ),
        OCRWord(
            text="01/15/2024",
            bbox=BoundingBox(x=110, y=60, width=100, height=20),
            confidence=0.92,
            line_num=2,
            block_num=1,
        ),
        OCRWord(
            text="Total:",
            bbox=BoundingBox(x=50, y=90, width=55, height=20),
            confidence=0.96,
            line_num=3,
            block_num=1,
        ),
        OCRWord(
            text="$1,234.56",
            bbox=BoundingBox(x=115, y=90, width=90, height=20),
            confidence=0.88,
            line_num=3,
            block_num=1,
        ),
        OCRWord(
            text="Widget",
            bbox=BoundingBox(x=50, y=200, width=70, height=20),
            confidence=0.91,
            line_num=5,
            block_num=2,
        ),
        OCRWord(
            text="Pack",
            bbox=BoundingBox(x=125, y=200, width=45, height=20),
            confidence=0.89,
            line_num=5,
            block_num=2,
        ),
        OCRWord(
            text="10",
            bbox=BoundingBox(x=400, y=200, width=25, height=20),
            confidence=0.94,
            line_num=5,
            block_num=2,
        ),
        OCRWord(
            text="$25.00",
            bbox=BoundingBox(x=500, y=200, width=65, height=20),
            confidence=0.92,
            line_num=5,
            block_num=2,
        ),
        OCRWord(
            text="$250.00",
            bbox=BoundingBox(x=650, y=200, width=75, height=20),
            confidence=0.90,
            line_num=5,
            block_num=2,
        ),
    ]


@pytest.fixture
def sample_ocr_result(sample_ocr_words: list[OCRWord]) -> OCRResult:
    """Pre-built OCR result."""
    return OCRResult(
        words=sample_ocr_words,
        raw_text=(
            "Invoice Number: INV-2024-001\nDate: 01/15/2024\n"
            "Total: $1,234.56\n\nWidget Pack  10  $25.00  $250.00"
        ),
        image_width=800,
        image_height=400,
    )


@pytest.fixture
def sample_regions(sample_ocr_words: list[OCRWord]) -> list[DocumentRegion]:
    """Pre-built document regions."""
    return [
        DocumentRegion(
            region_type=RegionType.HEADER,
            bbox=BoundingBox(x=50, y=10, width=300, height=30),
            words=[],
            confidence=0.9,
        ),
        DocumentRegion(
            region_type=RegionType.KEY_VALUE,
            bbox=BoundingBox(x=50, y=30, width=300, height=20),
            words=sample_ocr_words[:3],
            confidence=0.9,
        ),
        DocumentRegion(
            region_type=RegionType.KEY_VALUE,
            bbox=BoundingBox(x=50, y=60, width=160, height=20),
            words=sample_ocr_words[3:5],
            confidence=0.9,
        ),
        DocumentRegion(
            region_type=RegionType.KEY_VALUE,
            bbox=BoundingBox(x=50, y=90, width=155, height=20),
            words=sample_ocr_words[5:7],
            confidence=0.9,
        ),
        DocumentRegion(
            region_type=RegionType.LINE_ITEM,
            bbox=BoundingBox(x=50, y=190, width=680, height=30),
            words=sample_ocr_words[7:],
            confidence=0.8,
        ),
    ]


@pytest.fixture
def sample_extraction_result() -> ExtractionResult:
    """A fully populated extraction result for validation testing."""
    return ExtractionResult(
        document_type=DocumentType.INVOICE,
        fields={
            "date": ExtractedField(name="date", value="2024-01-15", confidence=0.9),
            "total": ExtractedField(name="total", value=1234.56, confidence=0.85),
            "subtotal": ExtractedField(name="subtotal", value=1143.11, confidence=0.8),
            "tax": ExtractedField(name="tax", value=91.45, confidence=0.8),
            "vendor_name": ExtractedField(name="vendor_name", value="ACME Corp", confidence=0.9),
        },
        line_items=[
            LineItem(
                description="Widget A",
                quantity=5,
                unit_price=100.00,
                total=500.00,
                confidence=0.85,
            ),
            LineItem(
                description="Widget B",
                quantity=3,
                unit_price=214.37,
                total=643.11,
                confidence=0.82,
            ),
        ],
        key_value_pairs=[
            KeyValuePair(key="Invoice Number", value="INV-001", confidence=0.9),
        ],
        raw_text="Invoice...",
        metadata=ProcessingMetadata(processing_time_seconds=1.5),
    )


@pytest.fixture
def settings() -> Settings:
    """Default test settings."""
    return Settings()
